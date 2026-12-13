"""A cover claim as a certificate, and its check by replay (``docs/coverage.md``).

:func:`certify` records what :func:`~jennings.coverage.components.cover_calls` claims, or
where the feed locations do not repeat what :func:`~jennings.coverage.segments.propose` finds;
:func:`verify` checks either from the certificate alone and :func:`closure` runs on to the
first repeat of the whole state.
"""

import hashlib
import math
from dataclasses import dataclass, field, fields, replace

import numpy as np
from tqdm import tqdm

from jennings import memo
from jennings.coverage import components as C
from jennings.coverage import driven as D
from jennings.coverage import inputs as I
from jennings.coverage import segments as S
from jennings.coverage import taints as T
from jennings.devices.mpu6502 import REG, periods_of

__all__ = [
    "Certificate",
    "Segmented",
    "Open",
    "Verdict",
    "Closure",
    "CARRIED",
    "REGISTERS",
    "TAINTS",
    "state_digest",
    "remap_digest",
    "from_dict",
    "by_segments",
    "by_driven",
    "certify",
    "verify",
    "closure",
]

#: Registers a call hands the next that the taint gives no entry taint: SP and B.
CARRIED = (REG + 3, REG + 12)
#: Every register a call hands the next (A is set at each call): X, Y, SP and the flags.
REGISTERS = tuple(REG + i for i in (1, 2, 3, 8, 9, 10, 11, 12, 13, 14))
_STAGE = 4
#: The calls, in those the components are learned over, that the feed locations are looked for
#: a repeat in before segments are tried.
_PROBE = 4
#: The calls segments may be cut and made again over, in those the feed locations have been
#: looked for a repeat in; past them, the repeat is looked for in twice as many.
_SPEND = 1
#: The calls a cover point takes at least before driven groups are looked for.
_DRIVEN = 16 * C.CHUNK
_LOAD, _STORE = C.ACCESSES.index("load"), C.ACCESSES.index("store")
_SITE = {0: "address", 1: "address", 2: "control"}
_WHAT = {0: "the address of the load", 1: "the address of the store", 2: "where control goes"}


def _nested(value, kind):
    """``value`` with every list or tuple in it, at any depth, made a ``kind``."""
    if isinstance(value, (list, tuple)):
        return kind(_nested(v, kind) for v in value)
    return value


class _Claim:
    """A certificate's fields to and from JSON-serialisable values."""

    def to_dict(self):
        """This certificate as JSON-serialisable values."""
        held = {f.name: getattr(self, f.name) for f in fields(self)}
        acc = [[pc, kind, list(at)] for (pc, kind), at in sorted(held["accesses"].items())]
        return {**{k: _nested(v, list) for k, v in held.items()}, "accesses": acc}

    @classmethod
    def from_dict(cls, d):
        """The certificate :meth:`to_dict` gave ``d`` of."""
        acc = {(pc, kind): tuple(at) for pc, kind, at in d["accesses"]}
        return cls(**{**{k: _nested(v, tuple) for k, v in d.items()}, "accesses": acc})


@dataclass(frozen=True)
class Certificate(_Claim):
    """What a cover claim asserts for one state and entry.

    Attributes:
        state: :func:`state_digest` of the state the calls start from.
        pc: the entry called.
        acc: A at each call.
        max_cycles: the cycles a call may take.
        exclude: ``(lo, hi)`` half-open address ranges taken to hold no state between calls.
        remap: the :func:`remap_digest` the calls ran under, None for no remap.
        feed: the locations every address and control transfer is a function of, ascending.
        preperiod: the first call whose entry the feed locations repeat at.
        period: the calls from it to that repeat.
        accesses: ``(pc, kind)`` (:data:`~jennings.coverage.components.LOAD` or
            :data:`~jennings.coverage.components.STORE`) to the addresses the instruction's
            data accesses take, ascending, as it names them (before any remap).
        edges: ``(pc, next)`` of consecutive instructions within a call, ascending.
        inputs: ``(lo, hi)`` ranges whose every load returns any byte, as from hardware.
        reads: ``(pc, address)`` of the loads of ``inputs``, ascending: not in ``accesses``.
        masks: ``(location, mask)`` of the feed locations of which only the bits of ``mask``
            take part in the repeat (no address, control transfer or such bit of a feed
            location depends on the others), ascending; every bit of the rest does.
    """

    state: str
    pc: int
    acc: int
    max_cycles: int
    exclude: tuple
    remap: str | None
    feed: tuple
    preperiod: int
    period: int
    accesses: dict = field(repr=False)
    edges: tuple = field(repr=False)
    inputs: tuple = ()
    reads: tuple = field(default=(), repr=False)
    masks: tuple = ()

    @property
    def calls(self):
        """The calls claimed to make every access and take every edge."""
        return self.preperiod + self.period


@dataclass(frozen=True)
class Segmented(_Claim):
    """What a cover claim by segments asserts for one state and entry.

    Attributes:
        state, pc, acc, max_cycles, remap, accesses, edges, inputs, reads: as
            :class:`Certificate` has them.
        volatile: ``(lo, hi)`` half-open address ranges no segment reads before writing.
        cuts: the PCs a call is cut at where it arrives at one after its first instruction.
        lead: the calls before the first one cut.
        free: ``(segment, location)``: locations other segments store that the segment's
            state does not depend on, whichever of their values they hold.
        values: ``(location, values)``: every value each of those holds where a segment ends.
        starts: the PC each segment of a call starts at.
        cycles: per segment the ``(preperiod, period)`` of its state: the entries of calls
            ``preperiod`` and ``preperiod + period`` are the first two from call ``lead`` on
            that are alike on it.
        feed: the locations of any segment's state, ascending.
        calls: the calls claimed to make every access and take every edge: every segment's
            state has repeated within them.
        driven: groups of addresses free for every segment, each group's together.
        tuples: per group, every tuple of values its addresses hold where a segment ends.
    """

    state: str
    pc: int
    acc: int
    max_cycles: int
    remap: str | None
    volatile: tuple
    cuts: tuple
    lead: int
    free: tuple
    values: tuple
    starts: tuple
    cycles: tuple
    feed: tuple
    calls: int
    accesses: dict = field(repr=False)
    edges: tuple = field(repr=False)
    driven: tuple = ()
    tuples: tuple = field(default=(), repr=False)
    inputs: tuple = ()
    reads: tuple = field(default=(), repr=False)

    @property
    def preperiod(self):
        """The first call from whose entry on every segment's state is in its cycle."""
        return max(mu for mu, _ in self.cycles)

    @property
    def period(self):
        """The calls after which the segments' states are all together as they were."""
        return math.lcm(*(lam for _, lam in self.cycles))


def from_dict(d):
    """The :class:`Certificate` or :class:`Segmented` whose ``to_dict`` gave ``d``."""
    return (Segmented if "cuts" in d else Certificate).from_dict(d)


class Segmenting(RuntimeError):
    """:func:`certify` asked for no segments at the point where it would search them: the
    feed locations do not repeat within the calls it probes, or have no cover point."""


@dataclass(frozen=True)
class Open:
    """Why :func:`certify` found no cover point within its limit.

    Attributes:
        calls: the entries observed, the feed locations alike at no two: their preperiod plus
            period is at least this.
        feed: the feed locations as learned.
        unrepeated: sets of feed locations, each depending on every other of its set, that
            with the locations they depend on repeated at no entry although those did.
        period: the least common multiple of the periods of the sets that did repeat with the
            locations they depend on; the feed locations' period is a multiple of it.
        segments: why no :class:`Segmented` was found either; not compared.
    """

    calls: int
    feed: tuple
    unrepeated: tuple
    period: int
    segments: str = field(default="", compare=False)


@dataclass(frozen=True)
class Verdict:
    """What :func:`verify` found.

    Attributes:
        ok: whether every condition holds.
        failed: the first condition that does not, None where all do: ``"input"`` (the state
            or settings are not the certificate's), ``"replay"`` (a call did not return),
            ``"repeat"`` (the feed locations at ``preperiod`` and ``preperiod + period`` differ,
            or repeat before), ``"accesses"``, ``"edges"`` (the replay makes one the certificate
            lacks), ``"address"``, ``"control"`` (a location outside the feed set taints one)
            or ``"autonomy"`` (one taints a feed location's end-of-call value). Of a
            :class:`Segmented`, ``"repeat"`` is a segment's state not repeating as certified,
            ``"autonomy"`` one not going on as its repeat has it, and there are
            ``"segments"`` (the calls are not cut alike, or not as certified), ``"volatile"``
            (a segment reads a volatile address before writing it) and ``"cycles"`` (the
            segments' longest runs could together pass ``max_cycles``). ``"inputs"``: a load
            of ``inputs`` is not shown to reach only stores to volatile addresses
            (``dependent`` names it).
        detail: that failure in words.
        calls: the calls replayed.
        accesses: ``(pc, kind)`` to the addresses the certificate lists that no replayed call
            takes.
        edges: the edges the certificate lists that no replayed call takes.
        assumed: locations in the certificate's ``exclude`` ranges that some call reads before
            writing, some call writes, and that taint an address, a control transfer or a feed
            location: the claim holds where they carry no state. Of a :class:`Segmented`, the
            ``volatile`` addresses a segment loads after storing to them: the claim holds
            where they read back what was stored. Of either, every other volatile address a
            call loads that is not an input: the claim holds where it reads what flat RAM holds.
        reads: ``(pc, address)`` of the replayed loads of inputs, ascending.
        dependent: a :class:`~jennings.coverage.inputs.Dependent` per such load site shown
            to reach more than stores to volatile addresses.
        reached: ``(pc, address, volatile)``: a volatile address a load's value is left in.
        forks: the runs made again with other bytes of the loads of inputs.
    """

    ok: bool
    failed: str | None = None
    detail: str = ""
    calls: int = 0
    accesses: dict = field(default_factory=dict)
    edges: tuple = ()
    assumed: tuple = ()
    reads: tuple = ()
    dependent: tuple = ()
    reached: tuple = ()
    forks: int = 0


@dataclass(frozen=True)
class Closure:
    """What :func:`closure` found.

    Attributes:
        end: ``"closed"`` where the whole state repeated, else as
            :meth:`~jennings.devices.mpu6502.NativeMPU.orbit` ends (``"open"`` at the limit).
        calls: the calls run.
        accesses: ``(pc, kind)`` to the addresses taken that the certificate lacks.
        edges: the edges taken that the certificate lacks.
    """

    end: str
    calls: int
    accesses: dict
    edges: tuple

    @property
    def ok(self):
        """Whether the state closed with no access or edge beyond the certificate."""
        return self.end == "closed" and not self.accesses and not self.edges


def state_digest(state):
    """The SHA-256 (hex) of ``state`` (see :func:`~jennings.coverage.components.machine`): its
    RAM, X, Y, SP and P."""
    m = C.machine(state)
    return hashlib.sha256(bytes(m.memory) + bytes([m.x, m.y, m.sp, m.p])).hexdigest()


def remap_digest(tables, pointer_opcodes=()):
    """The SHA-256 (hex) of the arguments of a :class:`~jennings.devices.mpu6502.Remap`."""
    h = hashlib.sha256()
    for pc in sorted(tables):
        h.update(int(pc).to_bytes(2, "little"))
        h.update(np.ascontiguousarray(tables[pc], "<i4").tobytes())
    h.update(bytes(sorted(set(pointer_opcodes))))
    return h.hexdigest()


def _spans(exclude):
    """``exclude`` (``range`` objects of step 1 or ``(lo, hi)`` pairs) as sorted ``(lo, hi)``
    tuples."""
    if any(isinstance(r, range) and r.step != 1 for r in exclude):
        raise ValueError("an excluded range has step 1")
    return C.spans(exclude)


def _remap_id(remap, remap_id):
    if (remap is None) != (remap_id is None):
        raise ValueError("a remap comes with its remap_id (remap_digest), and only then")
    return remap_id


def _first_repeat(rows, calls):
    """The first row of ``rows`` equal to row ``calls``."""
    return int(np.flatnonzero((rows[:calls] == rows[calls]).all(axis=1))[0])


def _grouped(keys, shift):
    """``{key >> shift: [key & mask]}`` of ascending ``keys``."""
    keys = np.asarray(keys, np.int64)
    head = keys >> shift
    start = np.flatnonzero(np.diff(head, prepend=-1))
    ends = np.append(start[1:], len(keys))
    low = keys & ((1 << shift) - 1)
    return {int(head[a]): low[a:b].tolist() for a, b in zip(start, ends)}


def _accesses(keys):
    """``{(pc, kind): addresses}`` of access keys ``pc << 17 | store << 16 | address``."""
    kinds = (C.LOAD, C.STORE)
    return {(k >> 1, kinds[k & 1]): tuple(at) for k, at in _grouped(np.unique(keys), 16).items()}


def _access_keys(accesses):
    """Ascending access keys of ``{(pc, kind): addresses}``."""
    out = [
        (np.int64(pc) << 17 | (kind == C.STORE) << 16) | np.asarray(at, np.int64)
        for (pc, kind), at in accesses.items()
    ]
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def _edge_keys(edges):
    e = np.asarray(edges, np.int64).reshape(-1, 2)
    return np.unique(e[:, 0] << 16 | e[:, 1])


def _edges(keys):
    return tuple(C.edge_pairs(keys))


def _census_accesses(ran, calls):
    """``{(pc, kind): addresses}`` of the data accesses of the first ``calls`` of ``ran``."""
    got = np.unique(ran.seen("accesses", calls)[0].astype(np.int64))
    out = {}
    for number, kind in ((_LOAD, C.LOAD), (_STORE, C.STORE)):
        mine = got[(got >> 16) & 7 == number]
        by_pc = _grouped((mine >> 19) << 16 | mine & 0xFFFF, 16)
        out.update({(pc, kind): tuple(at) for pc, at in by_pc.items()})
    return out


def _open(comps, ran):
    """:class:`Open` of ``comps`` on the entries ``ran`` recorded."""
    rows = C.masked(ran.rows(None, comps.persistent), comps.persistent, comps.masks)
    col = {c: i for i, c in enumerate(comps.persistent)}
    g = C.Graph(comps.deps, comps.feed)
    nodes = range(len(g))
    sets = g.closed(nodes)
    got = periods_of(rows, [sorted(col[c] for c in s) for s in sets]) if sets else ()
    first = {n: p for n, (p, _t) in zip(nodes, got)}
    unrepeated = [
        g.members[n]
        for n in nodes
        if first[n] is None and all(first[p] is not None for p in g.predecessors(n))
    ]
    period = math.lcm(*(p[1] for p in first.values() if p is not None))
    return Open(len(rows), tuple(sorted(comps.feed)), tuple(sorted(unrepeated)), period)


def _volatile(spans):
    """``spans`` less the stack page, which a :class:`Segmented` takes as it is."""
    out = []
    for lo, hi in spans:
        out += [(lo, min(hi, C.STACK.start)), (max(lo, C.STACK.stop), hi)]
    return tuple((lo, hi) for lo, hi in out if lo < hi)


# pylint: disable-next=too-many-arguments
def by_segments(
    state,
    pc,
    limit,
    *,
    acc=0,
    max_cycles=C.MAX_CYCLES,
    remap=None,
    remap_id=None,
    exclude=(C.STACK,),
    learn=C.CHUNK,
    afford=None,
    inputs=(),
):
    """``(certificate, found)``: the :class:`Segmented` of the cuts
    :func:`~jennings.coverage.segments.propose` finds for ``pc`` called from ``state``, and
    their :class:`~jennings.coverage.segments.Found`; ``afford`` as ``propose`` takes it, the
    rest as :func:`certify` takes them.

    Raises:
        jennings.coverage.segments.Refused: no cuts are found within ``limit`` calls.
    """
    remap_id, volatile = _remap_id(remap, remap_id), _volatile(_spans(exclude))
    kw, inputs = {"acc": acc, "max_cycles": max_cycles}, _spans(inputs)
    cuts, free, values, found = S.propose(
        state,
        pc,
        limit,
        volatile=volatile,
        learn=learn,
        remap=remap,
        afford=afford,
        inputs=inputs,
        **kw,
    )
    got = (cuts, free, values, (), (), found)
    return _segmented(state, pc, remap_id, volatile, kw, got), found


def _segmented(state, pc, remap_id, volatile, kw, got):
    """The :class:`Segmented` of ``got``: ``(cuts, free, values, driven, tuples, found)``."""
    cuts, free, values, driven, tuples, found = got
    accesses, reads = I.split(_accesses(found.trace.accesses), found.trace.inputs)
    return Segmented(
        state=state_digest(state),
        pc=pc,
        remap=remap_id,
        volatile=volatile,
        cuts=tuple(cuts),
        lead=found.trace.lead,
        free=tuple(free),
        values=tuple(sorted(values.items())),
        starts=found.trace.starts,
        cycles=found.cycles,
        feed=found.feed,
        calls=found.trace.lead + found.trace.calls,
        accesses=accesses,
        edges=_edges(found.trace.edges),
        driven=tuple(tuple(g) for g in driven),
        tuples=tuple(tuples),
        inputs=found.trace.inputs,
        reads=reads,
        **kw,
    )


def by_driven(state, pc, limit, *, comps=None, **kw):
    """``(certificate, found)``: the :class:`Segmented` of the driven groups, cuts and tuples
    :func:`~jennings.coverage.driven.propose` finds for ``pc`` called from ``state``, and
    their :class:`~jennings.coverage.segments.Found`; ``comps`` the components to propose
    from (learned over ``learn`` calls where None), ``kw`` as :func:`by_segments` takes them.

    Raises:
        jennings.coverage.segments.Refused: no driven groups are found within ``limit`` calls.
    """
    remap, learn = kw.get("remap"), kw.get("learn", C.CHUNK)
    remap_id, spans = _remap_id(remap, kw.get("remap_id")), _spans(kw.get("exclude", (C.STACK,)))
    run = {"acc": kw.get("acc", 0), "max_cycles": kw.get("max_cycles", C.MAX_CYCLES)}
    if comps is None:
        ranges = tuple(range(lo, hi) for lo, hi in spans)
        comps = C.learn(state, pc, min(learn, limit), exclude=ranges, remap=remap, **run)
    volatile, inputs = _volatile(spans), _spans(kw.get("inputs", ()))
    more = {"volatile": volatile, "exclude": spans, "learn": learn, "inputs": inputs}
    cuts, driven, tuples, found = D.propose(state, pc, limit, comps, remap=remap, **more, **run)
    got = (cuts, (), {}, driven, tuples, found)
    return _segmented(state, pc, remap_id, volatile, run, got), found


# pylint: disable-next=too-many-arguments
def certify(
    state,
    pc,
    limit,
    *,
    acc=0,
    max_cycles=C.MAX_CYCLES,
    remap=None,
    remap_id=None,
    exclude=(C.STACK,),
    learn=C.CHUNK,
    driven=False,
    inputs=(),
    machine=None,
    segments=True,
):
    """The :class:`Certificate` of the cover point of ``pc`` called from ``state``, as
    :func:`~jennings.coverage.components.cover` finds it. Where the feed locations do not
    repeat within ``limit`` calls, the :class:`Segmented` of the cuts
    :func:`~jennings.coverage.segments.propose` finds, else an :class:`Open`; one of
    :data:`_DRIVEN` calls or more replaced by the :class:`Segmented` of :func:`by_driven` if
    shorter.

    Args:
        state: as :func:`~jennings.coverage.components.machine` takes it.
        acc, max_cycles, remap, exclude: as
            :func:`~jennings.coverage.components.cover` takes them. For a :class:`Segmented`
            the ranges of ``exclude`` outside the stack page are its ``volatile``.
        remap_id: the :func:`remap_digest` of ``remap``, given with it.
        learn: the calls the components are first learned over (``cover``'s ``first``).
        driven: whether to look for driven groups too (each costs runs made again).
        inputs: ``(lo, hi)`` address ranges (as ``exclude``) whose every load returns any
            byte: never a feed, and listed apart as ``reads``.
        machine: a :class:`~jennings.machine.Machine`, whose answered addresses are then
            inputs and whose cap is the cycle limit (``docs/devices.md``).
        segments: False to raise :class:`Segmenting` where segments would be searched.

    Raises:
        RuntimeError: a call does not return or the feed locations do not settle, or with a
            ``machine`` a store certified reaches a control address.
        ValueError: ``machine`` is hosted (:meth:`~jennings.machine.Machine.hosted`).
    """
    if machine is not None and machine.hosted():
        raise ValueError("a certificate does not stand for a hosted machine's calls")
    if machine is not None:
        max_cycles, inputs = machine.cap(max_cycles), (*_spans(inputs), *machine.answered())
    run = (acc, max_cycles, remap, remap_id, exclude, learn)
    cert = _certify(state, pc, limit, run, driven, (inputs, segments))
    if machine is not None and not isinstance(cert, Open):
        if machine.writes_controls(_access_keys(cert.accesses)):
            raise RuntimeError("a store certified reaches a device's control address")
    return cert


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _certify(state, pc, limit, run, driven, given):
    """:func:`certify` without a machine; ``run`` its ``acc``, ``max_cycles``, ``remap``,
    ``remap_id``, ``exclude`` and ``learn``, ``given`` its ``inputs`` and ``segments``."""
    acc, max_cycles, remap, remap_id, exclude, learn = run
    inputs, segments = given
    remap_id, spans, inputs = _remap_id(remap, remap_id), _spans(exclude), _spans(inputs)
    kw = {"acc": acc, "max_cycles": max_cycles, "remap": remap}
    how = {"remap_id": remap_id, "spans": spans, "learn": learn, "inputs": inputs}
    how["segments"] = segments
    cert, comps = _joint(state, pc, limit, {**how, **kw})
    calls = limit if isinstance(cert, Open) else cert.calls - 1
    if not driven or calls < _DRIVEN:
        return cert
    try:
        shorter, _found = by_driven(
            state,
            pc,
            calls,
            remap_id=remap_id,
            exclude=spans,
            learn=learn,
            comps=comps,
            inputs=inputs,
            **kw,
        )
    except S.Refused:
        return cert
    return shorter if isinstance(cert, Open) or shorter.calls < cert.calls else cert


def _joint(state, pc, limit, how):
    """``(certificate, comps)``: what :func:`certify` finds without driven groups, and the
    components it learned; ``how`` its ``remap_id``, ``spans``, ``learn``, ``inputs`` and run
    keywords."""
    remap_id, spans, learn = how["remap_id"], how["spans"], how["learn"]
    kw = {k: how[k] for k in ("acc", "max_cycles", "remap")}
    exclude = tuple(range(lo, hi) for lo, hi in spans)
    learned = min(learn, limit)
    comps = C.learn(state, pc, learned, exclude=exclude, **kw)
    ran = C.Calls(state, pc, comps.persistent, **kw)

    def segmented(afford=None):
        if not how.get("segments", True):
            raise Segmenting("the feed locations have no cover point within the calls probed")
        try:
            more = {"exclude": spans, "learn": learn, "afford": afford, "inputs": how["inputs"]}
            return by_segments(state, pc, limit, remap_id=remap_id, **more, **kw)
        except S.Refused as e:
            return None if e.failed == "budget" else "%s: %s" % (e.failed, e.detail)

    def ended(cert):
        return cert, comps

    bound, repeats = min(limit, _PROBE * learned), [False]

    def afford(calls):
        nonlocal bound
        while not repeats[0] and int(_SPEND * bound) < calls:
            if bound >= limit:
                return None
            bound = min(limit, 2 * bound)
            repeats[0] = (
                ran.repeat(comps.feed, bound, learned, comps.masks) is not None
                or ran.failed is not None
            )
        if repeats[0]:
            raise S.Refused("budget", "the feed locations repeat within %d calls" % bound)
        return int(_SPEND * bound)

    cut = None
    if (
        bound < limit
        and ran.repeat(comps.feed, bound, learned, comps.masks) is None
        and ran.failed is None
    ):
        cut = segmented(afford)
        if isinstance(cut, tuple) and S.never_repeats(cut[1], comps.feed, limit):
            return ended(cut[0])
    calls, comps, ran = C.cover(
        state,
        pc,
        limit,
        exclude=exclude,
        first=learn,
        start=lambda cells: ran if tuple(cells) == ran.cells else None,
        comps=comps,
        **kw,
    )
    if calls is None:
        cut = cut or segmented()
        if isinstance(cut, str):
            return ended(replace(_open(comps, ran), segments=cut))
        return ended(cut[0])
    return ended(_covered(state, pc, how, ran, comps, calls))


def _covered(state, pc, how, ran, comps, calls):  # pylint: disable=too-many-arguments
    """The :class:`Certificate` of `ran`'s cover point at `calls` calls of entry `pc` from
    `state`, its feed and masks those of `comps`; ``how`` as :func:`_joint`'s."""
    feed = tuple(sorted(comps.feed))
    masks = {c: m for c, m in comps.masks.items() if c in comps.feed}
    preperiod = _first_repeat(C.masked(ran.rows(calls + 1, feed), feed, masks), calls)
    accesses, reads = I.split(_census_accesses(ran, calls), how["inputs"])
    return Certificate(
        state=state_digest(state),
        pc=pc,
        acc=how["acc"],
        max_cycles=how["max_cycles"],
        exclude=how["spans"],
        remap=how["remap_id"],
        feed=feed,
        preperiod=preperiod,
        period=calls - preperiod,
        accesses=accesses,
        edges=_edges(np.unique(ran.seen("edges", calls)[0])),
        inputs=how["inputs"],
        reads=reads,
        masks=tuple(sorted(masks.items())),
    )


def _mismatch(state, cert, remap_id, inputs=None):
    """What of ``state``, ``remap_id`` and ``inputs`` (None: the certificate's) is not
    ``cert``'s, None where all is."""
    if state_digest(state) != cert.state:
        return "the state is not the one certified"
    if remap_id != cert.remap:
        return "the remap is not the one certified"
    if inputs is not None and _spans(inputs) != tuple(cert.inputs):
        return "the inputs are not those certified"
    if I.split(cert.accesses, cert.inputs)[1]:
        return "a load of an input is among the accesses, not the reads"
    if any(not C.excluded([a], cert.inputs)[0] for _, a in cert.reads):
        return "a read is of an input"
    if isinstance(cert, Segmented):
        if len(cert.cycles) != len(cert.starts) or not 0 <= cert.lead < cert.calls:
            return "a cycle per segment, and a cut call"
        if any(mu < cert.lead or lam < 1 for mu, lam in cert.cycles):
            return "a preperiod is at least the leading calls and a period at least 1"
        return _driven_mismatch(cert)
    if cert.preperiod < 0 or cert.period < 1:
        return "a preperiod is at least 0 and a period at least 1"
    if any(loc not in cert.feed or not 0 <= m < 0xFF for loc, m in cert.masks):
        return "a mask is of a feed location and leaves some bit out"
    return None


def _driven_mismatch(cert):
    """What of ``cert``'s driven groups and their tuples is malformed, None where none is."""
    cells = [c for g in cert.driven for c in g]
    if len(set(cells)) != len(cells) or not all(0 <= c < REG for c in cells):
        return "a driven group is of addresses, none in another group"
    if any(not g for g in cert.driven) or len(cert.tuples) != len(cert.driven):
        return "a driven group has addresses and tuples"
    if not all(0 <= v < 256 for held in cert.tuples for t in held for v in t):
        return "a driven group's values are bytes"
    if any(len(t) != len(g) for g, held in zip(cert.driven, cert.tuples) for t in held):
        return "a driven group's tuples have a value per address"
    if set(cells) & {loc for _, loc in cert.free}:
        return "a driven address is not free"
    return None


_TAINT = T.TAINT
#: The taints :func:`verify` takes.
TAINTS = T.TAINTS


def _outside(got, cert, written):
    """``(sites, deps, assumed)`` of a learner's result ``got``: what state outside ``cert``'s
    feed set taints.

    Memory is state where ``written`` (some call writes it), a register where the learner has it
    persistent; the rest holds one value at every entry.

    Returns:
        sites: ``(pc << 2 | kind, loc)``, ``loc`` not excluded tainting an address or control.
        deps: ``(loc, src)``, ``src`` not excluded tainting feed location ``loc``.
        assumed: the excluded locations tainting either.
    """
    held = np.array(sorted(set(cert.feed) | set(CARRIED)), np.int64)
    persistent = np.frombuffer(got["persistent"], np.uint32).astype(np.int64)

    def state(loc):
        return np.where(loc < REG, np.isin(loc, written), np.isin(loc, persistent))

    s = np.frombuffer(got["sites"], np.uint64).astype(np.int64)
    key, loc = s >> C.SITE_BITS, s & ((1 << C.SITE_BITS) - 1)
    at = (key & 3 != 3) & state(loc) & ~np.isin(loc, held)
    key, loc = key[at], loc[at]
    d = np.frombuffer(got["deps"], np.uint64).astype(np.int64)
    dst, src = d >> 32, d & 0xFFFFFFFF
    at = np.isin(dst, held) & (src != dst) & state(src) & ~np.isin(src, held)
    dst, src = dst[at], src[at]
    ex_s, ex_d = C.excluded(loc, cert.exclude), C.excluded(src, cert.exclude)
    assumed = np.union1d(loc[ex_s], src[ex_d])
    return (
        list(zip(key[~ex_s].tolist(), loc[~ex_s].tolist())),
        list(zip(dst[~ex_d].tolist(), src[~ex_d].tolist())),
        tuple(assumed.tolist()),
    )


def _bits_outside(got, cert, kind):
    """Where a feed location's bits outside its mask reach what ``cert`` leans on, in the
    bit-tracking learner's ``got``: ``"sites"`` ``(pc << 2 | kind, loc)`` of an address or
    control site, ``"deps"`` ``(loc, src)`` of a feed location ``loc``'s masked bits."""
    mask = dict(cert.masks)
    if not mask:
        return []
    if kind == "sites":
        s = np.frombuffer(got["bit_sites"], np.uint64).astype(np.int64)
        key, loc, bits = s >> 26, (s >> 8) & 0x3FFFF, s & 0xFF
        held = np.array([mask.get(c, 0xFF) for c in loc.tolist()], np.int64)
        at = (key & 3 != 3) & (bits & ~held != 0)
        return list(zip(key[at].tolist(), loc[at].tolist()))
    keys = np.frombuffer(got["bit_deps"], np.uint64).astype(np.int64)
    rows = np.frombuffer(got["bit_rows"], np.uint64).tolist()
    feed, out = set(cert.feed), []
    for dst, src, m in zip((keys >> 32).tolist(), (keys & 0xFFFFFFFF).tolist(), rows):
        if dst not in feed or src not in feed:
            continue
        want = mask.get(dst, 0xFF)
        bits = 0
        for i in range(8):
            if want >> i & 1:
                bits |= m >> (8 * i) & 0xFF
        if bits & ~mask.get(src, 0xFF) & 0xFF:
            out.append((dst, src))
    return out


def _replay(state, cert, remap):
    """``(failure, accesses, edges)`` of the certified calls: their data access and edge keys.

    ``failure`` is the ``(condition, detail)`` of a call that does not return or of feed
    locations that do not first repeat at the certified entries, else None."""
    held = sorted(set(cert.feed) | set(CARRIED))
    args = (cert.pc, cert.acc, cert.max_cycles)
    end, states, acc, edges = C.machine(state).orbit(*args, cert.calls, cells=held, remap=remap)
    acc, edges = np.asarray(acc, np.int64), np.asarray(edges, np.int64)
    if end not in ("open", "closed", "cycles"):
        return ("replay", "call %d ended as %r" % (states - 1, end)), acc, edges
    stop, rows = C.machine(state).trajectory(*args, cert.calls + 1, held, remap)
    rows = C.masked(np.asarray(rows, np.uint8), held, dict(cert.masks))
    if stop != "sp":
        return ("replay", "call %d ended at %r, not its RTS" % (len(rows) - 1, stop)), acc, edges
    differ = np.flatnonzero(rows[cert.preperiod] != rows[cert.calls])
    if differ.size:
        loc = C.location(held[int(differ[0])])
        how = "%s differs at the entries of calls %d and %d" % (loc, cert.preperiod, cert.calls)
        return ("repeat", how), acc, edges
    if states < cert.calls:
        how = "the feed locations already repeat at the entry of call %d" % states
        return ("repeat", how), acc, edges
    return None, acc, edges


def _uncertified(name, key):
    """The detail of access or edge ``key`` the certificate lacks."""
    if name == "accesses":
        kind = ("load", "store")[key >> 16 & 1]
        how = "the %s at $%04X of $%04X" % (kind, key >> 17, key & 0xFFFF)
    else:
        how = "the edge from $%04X to $%04X" % (key >> 16, key & 0xFFFF)
    return how + " is not certified"


def _lacking(acc, edges, mine, theirs):
    """``(condition, detail)`` of the first access or edge key of ``acc`` and ``edges`` that
    the certificate's ``mine`` and ``theirs`` lack, None where they lack none."""
    for name, new in (
        ("accesses", np.setdiff1d(acc, mine)),
        ("edges", np.setdiff1d(edges, theirs)),
    ):
        if new.size:
            return name, _uncertified(name, int(new[0]))
    return None


def _claimed(cert, found):
    """``(condition, detail)`` of the first of ``cert``'s claims of its segments that
    ``found`` does not bear out, None where it bears out all."""
    trace = found.trace
    if trace.starts != cert.starts:
        how = "the calls have %d segments, from %s, not those certified"
        return "segments", how % (len(trace.starts), " ".join("$%04X" % p for p in trace.starts))
    for seg, (got, mine) in enumerate(zip(found.cycles, cert.cycles)):
        if got != mine:
            cells = " ".join(C.location(c) for c in found.parts.cells[seg][:8])
            how = "no entry within the calls" if got is None else "the entries of calls %d and %d"
            how %= () if got is None else (got[0], sum(got))
            which = "segment %d (from $%04X)" % (seg, trace.starts[seg])
            return "repeat", "the state of %s (%s) repeats at %s" % (which, cells, how)
    if found.feed != cert.feed:
        odd = sorted(set(found.feed) ^ set(cert.feed))[0]
        return "repeat", "%s is of a segment's state or of the feed, not both" % C.location(odd)
    return None


def _verify_segments(state, cert, remap):
    """The :class:`Verdict` on the :class:`Segmented` ``cert`` for ``state``."""
    try:
        found = S.examine(
            state,
            cert.pc,
            cert.calls,
            cert.cuts,
            lead=cert.lead,
            free=cert.free,
            values=dict(cert.values),
            driven=cert.driven,
            tuples=cert.tuples,
            acc=cert.acc,
            max_cycles=cert.max_cycles,
            remap=remap,
            volatile=cert.volatile,
            inputs=cert.inputs,
        )
    except RuntimeError as e:
        return Verdict(False, "replay", str(e), calls=cert.calls)
    except S.Refused as e:
        return Verdict(False, e.failed, e.detail, calls=cert.calls)
    trace = found.trace
    acc, edges = trace.accesses, trace.edges
    mine, theirs = _access_keys(cert.accesses), _edge_keys(cert.edges)
    seen = {
        "calls": cert.calls,
        "accesses": _accesses(np.setdiff1d(mine, acc)),
        "edges": _edges(np.setdiff1d(theirs, edges)),
        "assumed": found.assumed,
    }
    mine = np.union1d(mine, I.load_keys(cert.reads))
    failure = _claimed(cert, found) or _lacking(acc, edges, mine, theirs)
    if not failure and cert.inputs and (trace.fed or I.loads_of(acc, cert.inputs).size):
        again = {seg for seg, runs in enumerate(trace.runs) if runs > trace.calls}
        how = (cert.volatile, cert.cuts, cert.lead, again)
        failure, more = I.verified(state, cert, (remap, acc), how, S.registers_fed(trace))
        seen.update(more)
    return Verdict(False, *failure, **seen) if failure else Verdict(True, **seen)


# pylint: disable-next=too-many-arguments,too-many-locals
def verify(
    state, certificate, *, remap=None, remap_id=None, taint="calls", inputs=None, census=None
):
    """The :class:`Verdict` on ``certificate`` for ``state``, by replay of its calls.

    Checked in the order :attr:`Verdict.failed` lists; the taint is by data alone, of every
    location some replayed call writes. A :class:`Segmented` is checked without a taint,
    by :func:`~jennings.coverage.segments.examine` of its calls.

    Args:
        remap, remap_id: the remap certified under and its :func:`remap_digest`, if any.
        taint: ``"calls"`` taints every call, ``"classes"`` the first call of each class of a
            census of them, checked against the replay (``docs/coverage.md``).
        inputs: the certificate's ``inputs``, None to take them from it.
        census: for ``"classes"``, a census of exactly the certified calls (:func:`classes_of`)
            to take, None to run one.
    """
    cert = certificate
    why = _mismatch(state, cert, _remap_id(remap, remap_id), inputs)
    if why:
        return Verdict(False, "input", why)
    if isinstance(cert, Segmented):
        return _verify_segments(state, cert, remap)
    failure, acc, edges = _replay(state, cert, remap)
    if failure:
        return Verdict(False, *failure, calls=cert.calls)
    mine, theirs = _access_keys(cert.accesses), _edge_keys(cert.edges)
    found = {
        "calls": cert.calls,
        "accesses": _accesses(np.setdiff1d(mine, acc)),
        "edges": _edges(np.setdiff1d(theirs, edges)),
    }
    lacking = _lacking(acc, edges, np.union1d(mine, I.load_keys(cert.reads)), theirs)
    if lacking:
        return Verdict(False, *lacking, **found)
    stores = acc[acc >> 16 & 1 == 1] & 0xFFFF
    written = np.union1d(stores, np.arange(C.STACK.start, C.STACK.stop))
    if taint == "classes":
        got = T.taint_classes(state, cert, written.tolist(), remap, census, (acc, edges))
        if got is None:
            how = "the census classes are not the calls replayed"
            return Verdict(False, "replay", how, **found)
    else:
        got = _TAINT[taint](state, cert, written.tolist(), remap)
    got = got.learned()
    wrote = np.frombuffer(got["written"], np.uint16).astype(np.int64)
    if np.setdiff1d(wrote, written).size or not np.array_equal(
        np.frombuffer(got["edges"], np.uint64).astype(np.int64), edges
    ):
        return Verdict(False, "replay", "the tainted calls are not the calls replayed", **found)
    sites, deps, assumed = _outside(got, cert, wrote)
    sites, deps = sites + _bits_outside(got, cert, "sites"), deps + _bits_outside(got, cert, "deps")
    loads = np.union1d(np.asarray(assumed, np.int64), I.loads_of(acc, _volatile(cert.exclude)))
    found["assumed"] = tuple(loads[~C.excluded(loads, cert.inputs)].tolist())
    if cert.inputs and (I.loads_of(acc, cert.inputs).size or I.tainted(got, cert.inputs)):
        failure, more = I.verified(state, cert, (remap, acc), (_volatile(cert.exclude), (), 0, ()))
        found.update(more)
        if failure:
            return Verdict(False, *failure, **found)
    if sites:
        key, loc = min(sites, key=lambda s: (s[0] & 3 != 2, s))
        how = "%s at $%04X is tainted by %s, outside the feed set"
        how %= (_WHAT[key & 3], key >> 2, C.location(loc))
        return Verdict(False, _SITE[key & 3], how, **found)
    if deps:
        dst, src = deps[0]
        how = "%s is tainted by %s, outside the feed set" % (C.location(dst), C.location(src))
        return Verdict(False, "autonomy", how, **found)
    return Verdict(True, **found)


def _orbit(m, cert, limit, **state):
    """:meth:`~jennings.devices.mpu6502.NativeMPU.orbit` of ``cert``'s calls on ``m``."""
    return memo.orbit(m, cert.pc, cert.acc, cert.max_cycles, limit, **state)[:4]


def closure(state, certificate, limit, *, remap=None, remap_id=None, inputs=None):
    """The :class:`Closure` of ``certificate``'s calls from ``state`` within ``limit`` calls.

    The state is every register a call hands the next, the stack page and the memory the calls
    store to. The calls run in stages, each from ``state`` over more calls than the last; a
    stage that stores to an address not yet in the state is run again with it. Each stage is
    :func:`jennings.memo.orbit`, which gives what
    :meth:`~jennings.devices.mpu6502.NativeMPU.orbit` gives; ``inputs`` as :func:`verify`
    takes them, the loads of inputs among what the certificate has."""
    cert = certificate
    why = _mismatch(state, cert, _remap_id(remap, remap_id), inputs)
    if why:
        raise ValueError(why)
    mine, theirs = _access_keys(cert.accesses), _edge_keys(cert.edges)
    mine = np.union1d(mine, I.load_keys(cert.reads))
    stores = mine[mine >> 16 & 1 == 1] & 0xFFFF
    n = min(limit, max(_STAGE * cert.calls, C.CHUNK))
    with tqdm(
        total=limit, desc="closure", unit="call", disable=limit <= C.CHUNK, mininterval=1
    ) as progress:
        while True:
            cells = np.union1d(stores, np.arange(C.STACK.start, C.STACK.stop)).tolist()
            end, states, acc, edges = _orbit(
                C.machine(state), cert, n, cells=cells + list(REGISTERS), remap=remap
            )
            acc, edges = np.asarray(acc, np.int64), np.asarray(edges, np.int64)
            new = np.setdiff1d(acc[acc >> 16 & 1 == 1] & 0xFFFF, stores)
            if new.size:
                stores = np.union1d(stores, new)
                continue
            calls = states - (end == "open")
            progress.update(calls - progress.n)
            if end != "open" or n >= limit:
                break
            n = min(limit, _STAGE * n)
    return Closure(
        end, calls, _accesses(np.setdiff1d(acc, mine)), _edges(np.setdiff1d(edges, theirs))
    )
