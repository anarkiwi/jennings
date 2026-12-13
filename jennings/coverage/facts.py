# pylint: disable=too-many-lines
"""Run facts of a repeatedly called entry from each start state, proven by the whole state's
repeat or by a verified certificate with every load of an input range an input: accesses, edges,
self-modified cell values, data bytes' stored values, scratch bytes and access slots
(docs/facts.md).
"""

import dataclasses
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import reduce

import numpy as np
from deity_informant.cgen.facts import union
from tqdm import tqdm

from jennings import memo
from jennings.coverage import certificate as V
from jennings.coverage import components as C
from jennings.coverage.cfg import instruction_bytes, stored_first
from jennings.coverage.entry import entered, stub
from jennings.coverage.threads import _beside
from jennings.decoding import LENGTH
from jennings.devices.mpu6502 import Cancel, Stored, Valued
from jennings.isa import RMW_MNEMONICS
from jennings.machine import cap
from jennings.opcodes import OPCODES

#: The calls a certificate or closure may cover at most.
LIMIT = 2_000_000
#: The calls the whole-state memo may run before a state takes the certificate route.
MEMO_LIMIT = 1 << 22
#: The calls the whole-state memo runs before a state's flow is tried, and those it is learned
#: over (:func:`flowed`).
QUICK = memo.QUICK
#: The cycles one call may take.
MAX_CYCLES = 10_000_000
#: How :func:`certify` has ``verify`` taint the calls: each class's first call, restored, the
#: classes checked against the replay.
TAINT = "classes"
#: What a certified fact rests on, beside the check itself.
ASSUMED = (
    "the native 6502 core is the machine and its flow tables name every input of each output",
    "every load of an input range is an input whose value steers only hardware writes",
    "no excluded location (the stack page, the volatile ranges) carries state",
    "the host calls the entry with A = 0 only",
)
#: The :class:`Facts` fields :func:`slot_sets` gives.
SLOTS = ("slots", "bases", "state_slots", "state_bases")


@dataclass(frozen=True)
class Facts:
    """The accesses, instructions and edges of an entry's calls from its start states.

    ``accesses`` ``{(pc, store): frozenset}``; ``proven`` ``{pc: how}``; ``certificates`` each
    state's JSON-ready record, a certificate's or a closure's; ``states`` each state's own
    ``accesses``. :func:`certify` with ``values`` sets the rest, each None where unproven;
    with a machine ``entry`` holds the entry registers and ``driver`` the host's accesses
    between calls (fields in docs/facts.md).
    """

    accesses: dict = field(default_factory=dict)
    executed: frozenset = frozenset()
    edges: frozenset = frozenset()
    proven: dict = field(default_factory=dict)
    certificates: tuple = ()
    states: tuple = ()
    assumed: tuple = ()
    cells: dict = None
    scratch: frozenset = None
    slots: dict = None
    bases: dict = None
    state_slots: tuple = None
    state_bases: tuple = None
    entry: dict = None
    driver: frozenset = None


class Unproven(RuntimeError):
    """A run fact asked for that no verified certificate proves."""


class Segmenting(Unproven):
    """A certificate asked for without segments where it would search them."""


class Dependent(Unproven):
    """A certificate refused because a hardware read steers more than hardware writes:
    `sites` holds the verdict's ``Dependent`` of each read site."""

    def __init__(self, pc, sites):
        self.sites = tuple(sites)
        words = "; ".join(d.detail for d in self.sites)
        super().__init__(f"play at ${pc:04X} depends on input: {words}")


def exclude(volatile):
    """The ranges a certificate takes to carry no state: the stack page and `volatile`."""
    return ((C.STACK.start, C.STACK.stop), *volatile)


def _flat(image):
    """The first 64 KiB of `image` as bytes."""
    return bytes(image)[:0x10000]


def census(calls, n):
    """``(census, classes)``: the census of :class:`~.components.Calls` `calls`, run on to at
    least `n` calls, and how many of its classes the first `n` calls make (classes are numbered
    in order of first call); ``(None, 0)`` where a call fails."""
    try:
        cen = calls.run(max(calls.calls, n)).census
    except RuntimeError:
        return None, 0
    lo, hi = 0, cen.classes
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if cen.first(mid) < n else (lo, mid)
    return cen, lo


# pylint: disable-next=too-many-arguments
def certificate(
    image,
    pc,
    volatile=(),
    taint=None,
    *,
    limit=LIMIT,
    max_cycles=MAX_CYCLES,
    inputs=(),
    calls=None,
    machine=None,
    segments=True,
):
    """(certificate, verdict) of entry `pc` called again and again with ``A = 0`` from the
    flat `image`, every load of `inputs` (and `machine`'s addresses) an input; :class:`Unproven`
    where there is no cover point within `limit` calls or the verdict is not clean, and
    :class:`Segmenting` where `segments` is False and segments would be searched. `calls`, a
    :class:`~.components.Calls` of the entry, holds the census ``"classes"`` taints."""
    image = _flat(image)
    try:
        cert = V.certify(
            image,
            pc,
            limit,
            max_cycles=max_cycles,
            exclude=exclude(volatile),
            inputs=inputs,
            machine=machine,
            segments=segments,
        )
    except V.Segmenting as e:
        raise Segmenting(f"play at ${pc:04X} needs segments: {e}") from e
    except RuntimeError as e:
        raise Unproven(f"play at ${pc:04X} is not certified: {e}") from e
    if isinstance(cert, V.Open):
        raise Unproven(f"play at ${pc:04X} has no cover point within {limit} calls")
    kw = {} if taint is None else {"taint": taint}
    if taint == "classes" and calls is not None:
        cen = census(calls, int(cert.calls))[0]
        kw["census"] = cen if cen is None or cen.calls == cert.calls else cen.prefix(cert.calls)
    verdict = V.verify(image, cert, **kw)
    if verdict.dependent:
        raise Dependent(pc, verdict.dependent)
    if not verdict.ok:
        raise Unproven(f"play at ${pc:04X}: {verdict.failed}")
    if verdict.assumed:
        held = " ".join(C.location(a) for a in verdict.assumed)
        raise Unproven(f"play at ${pc:04X} assumes {held} hold what flat RAM holds")
    return cert, verdict


@dataclass(frozen=True)
class Closed:
    """The whole state's repeat: every call is one of the first ``calls`` again, and those
    make ``accesses`` ``{(pc, store): frozenset}`` and ``edges`` ``(pc, next)``."""

    calls: int
    accesses: dict
    edges: tuple
    reads: int = 0
    entry: tuple = None
    driver: tuple = None


# pylint: disable-next=too-many-arguments
def closure(
    image, pc, volatile=(), *, limit=MEMO_LIMIT, max_cycles=MAX_CYCLES, inputs=(), machine=None
):
    """:class:`Closed` of entry `pc` called again and again with ``A = 0`` from the flat `image`
    by :func:`jennings.memo.orbit` over :func:`jennings.memo.state_cells`, `volatile` and
    `inputs` volatile but where `machine` answers; None where it stays open within `limit`
    calls, a call loads a volatile address, jams or does not return by the RTS of its own
    frame within `max_cycles`."""
    spans = [range(lo, hi) for lo, hi in (*volatile, *inputs)]
    held = spans if machine is None else machine.volatile(spans)
    cells = memo.state_cells(keep=(range(0x10000),), volatile=held)
    m, more = C.machine(_flat(image)), {} if machine is None else {"machine": machine}
    got = memo.orbit(m, pc, 0, max_cycles, limit, cells=cells, volatile=spans, **more)
    end, calls, acc, edges, stats = got
    if end != "closed":
        return None
    out = {}
    for (q, kind), at in V._accesses(np.asarray(acc, np.int64)).items():
        out[(q, kind == C.STORE)] = frozenset(at)
    reads = stats["devices"]["reads"] if machine is not None else 0
    if machine is None:
        return Closed(int(calls), out, V._edges(np.asarray(edges, np.int64)), reads)
    dev = stats["devices"]
    entry = tuple(map(tuple, dev["entry"]))
    driver = tuple((int(a), bool(s)) for a, s in dev["driver"])
    return Closed(int(calls), out, V._edges(np.asarray(edges, np.int64)), reads, entry, driver)


@dataclass(frozen=True)
class Flowed:
    """Every access and edge of an entry's calls by the flow of ``calls`` calls
    (:func:`flowed`): ``route`` ``"fed"`` where the fed cells repeat within them, every later
    call then one of them again, or ``"kept"`` where the kept cells do and each unit, followed
    through their cycle, met no situation those calls had not; ``feed`` the fed cells."""

    calls: int
    accesses: dict
    edges: tuple
    route: str
    feed: tuple = ()


# pylint: disable-next=too-many-arguments,too-many-locals
def flowed(
    image, pc, volatile=(), *, learn=None, max_cycles=MAX_CYCLES, inputs=(), far=0, beyond=0
):
    """:class:`Flowed` of entry `pc` called with ``A = 0`` from the flat `image` by
    :func:`jennings.memo.flow`'s fed or kept route over `learn` calls (None: :data:`QUICK`),
    `volatile` and `inputs` volatile, and with `far` by its ``fed-far`` or ``kept-far`` route
    within `far` calls; a kept route may run `beyond` situations beyond its calls (None:
    ``kept.RUNS``). None where no route completes, a call loads a volatile address or does
    not return (docs/facts.md)."""
    spans = [range(lo, hi) for lo, hi in (*volatile, *inputs)]
    learn = QUICK if learn is None else learn
    mpu, cache = C.machine(_flat(image)), {}
    found = memo._fed(mpu, pc, 0, max_cycles, learn, spans, cache, runs=beyond)
    if found is None and far:
        found = memo._far(mpu, pc, 0, max_cycles, far, learn, spans, cache, beyond)
    if found is None:
        return None
    acc, edges, stats = found
    out = {}
    for (q, kind), at in V._accesses(np.asarray(acc, np.int64)).items():
        out[(q, kind == C.STORE)] = frozenset(at)
    calls = stats["tail"] + stats["period"] if "tail" in stats else stats["learned"]
    if stats["route"].startswith("kept"):
        calls = stats["learned"]
    edges = V._edges(np.asarray(edges, np.int64))
    feed = tuple(sorted(next(reversed(cache.values()))[0].feed))
    return Flowed(int(calls), out, edges, stats["route"], feed)


#: The entry registers :func:`entry_sets` gives, and each flag's bit in P.
REGISTERS = ("a", "x", "y", "c", "z", "i", "d", "v", "n")
_FLAG_BITS = {"c": 0, "z": 1, "i": 2, "d": 3, "v": 6, "n": 7}


def entry_sets(entries):
    """``{register: tuple of values}`` over ``entries``, ``(A, X, Y, P)`` tuples, for each of
    :data:`REGISTERS` (a flag 0 or 1)."""
    out = {r: set() for r in REGISTERS}
    for a, x, y, p in entries:
        out["a"].add(a)
        out["x"].add(x)
        out["y"].add(y)
        for f, bit in _FLAG_BITS.items():
            out[f].add(p >> bit & 1)
    return {r: tuple(sorted(v)) for r, v in out.items()}


def accesses(cert):
    """``{(pc, store): frozenset of addresses}`` of a certificate's accesses."""
    out = {}
    for (q, kind), at in cert.accesses.items():
        key = (q, kind == C.STORE)
        out[key] = out.get(key, frozenset()) | frozenset(at)
    return out


# pylint: disable-next=too-many-arguments
def certify(
    states,
    pc,
    volatile=(),
    values=False,
    *,
    limit=LIMIT,
    max_cycles=MAX_CYCLES,
    inputs=(),
    assumed=ASSUMED,
    memo_limit=MEMO_LIMIT,
    workers=None,
    machine=None,
    entry=None,
):
    """The :class:`Facts` of entry `pc` from each of `states` (flat images, in order), each
    proven by its :func:`closure` within `memo_limit` calls (0: none), by its flow
    (:func:`flowed`) where the closure stays open past :data:`QUICK` of them, else by
    :func:`certificate`, or by its far flow where that is refused; with `values`, each state's
    record holds its cells, scratch and slots, and ``cells`` (None where a state leaves one
    open), ``scratch`` and :data:`SLOTS` join them. The distinct states are proven on up to
    `workers` threads (None: one per CPU this process may run on). A `machine` answers the
    closure's reads (docs/devices.md). With `entry`, ``((A, X, Y, P), address)``, every call
    enters `pc` with those registers by the :func:`stub` at ``address`` of each state, which no
    call may load or store (docs/facts.md#entry-registers); not with a `machine`, which gives
    its own."""
    run = {"limit": limit, "max_cycles": max_cycles, "inputs": inputs}
    if machine is not None:
        run["machine"] = machine
    start, code = pc, b""
    if entry is not None:
        if machine is not None:
            raise ValueError("a machine gives the entry registers itself")
        regs, start = tuple(map(int, entry[0])), int(entry[1])
        code = stub(pc, regs)
        states = [entered(s, start, code) for s in states]
    todo = sorted({bytes(s) for s in states})

    def prove(state):
        return _proved(state, start, volatile, values, run, memo_limit)

    own, edges, records = {}, set(), {}
    for state, (acc, more, rec) in zip(todo, each(prove, todo, workers)):
        if code:
            acc, more, rec = _unstubbed(pc, range(start, start + len(code)), (acc, more, rec))
        own[state], records[state] = acc, rec
        edges.update(more)
    per = tuple(own[bytes(s)] for s in states)
    hows = sorted({records[bytes(s)]["how"] for s in states})
    facts = Facts(
        reduce(union, per, {}),
        _executed(pc, edges),
        frozenset(edges),
        {pc: "+".join(hows)},
        tuple(records[bytes(s)] for s in states),
        per,
        tuple(assumed),
    )
    if code:
        facts = dataclasses.replace(facts, entry=entry_sets([regs]))
    if machine is not None:
        got = [records[bytes(s)].get("entry") for s in states]
        if all(e is not None for e in got):
            entry = entry_sets(tuple(e) for es in got for e in es)
            hosts = [records[bytes(s)]["driver"] for s in states]
            driver = frozenset((a, s) for h in hosts for a, s in h)
            facts = dataclasses.replace(facts, entry=entry, driver=driver)
    if not values:
        return facts
    sets = cell_sets(facts)
    return dataclasses.replace(
        facts,
        cells=None if sets is None else {a: tuple(v) for a, v in sets.items()},
        scratch=scratch_set(facts),
        **dict(zip(SLOTS, slot_sets(facts))),
    )


def _unstubbed(pc, span, proved):
    """``(accesses, edges, record)`` of `proved`, a state's as :func:`_proved` gives them from
    the :func:`stub` in `span`, without the stub's own instructions; raises :class:`Unproven`
    where another instruction loads or stores a byte of it."""
    acc, edges, record = proved
    acc = {k: at for k, at in acc.items() if k[0] not in span}
    hit = sorted({a for at in acc.values() for a in at if a in span})
    if hit:
        raise Unproven(f"play at ${pc:04X} accesses its entry stub at ${hit[0]:04X}")
    edges = tuple(e for e in edges if e[0] not in span)
    record = dict(record)
    for name in ("slots", "pairs"):
        if name in record:
            kept = {k: v for k, v in record[name].items() if _unslot(k)[0] not in span}
            record[name] = kept
    if "slots_open" in record:
        record["slots_open"] = [q for q in record["slots_open"] if int(q, 16) not in span]
    return acc, edges, record


def each(prove, todo, workers=None):
    """``[prove(item) for item in todo]`` on up to `workers` threads (None: one per CPU this
    process may run on); the first item to raise, in order, raises, and the native drives of
    the items after it are stopped (:class:`~jennings.devices.mpu6502.Cancel`)."""
    jobs = max(1, min(workers or len(os.sched_getaffinity(0)), len(todo)))
    out = []
    with tqdm(total=len(todo), desc="certify", unit="state") as progress:
        if jobs == 1:
            for item in todo:
                out.append(prove(item))
                progress.update()
            return out
        scope = Cancel()

        def scoped(item):
            scope.enter()
            try:
                return prove(item)
            finally:
                scope.leave()

        pool = ThreadPoolExecutor(jobs)
        try:
            for fut in [pool.submit(scoped, item) for item in todo]:
                out.append(fut.result())
                progress.update()
        except BaseException:
            scope.cancel()
            raise
        finally:
            pool.shutdown(cancel_futures=True)
    return out


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _proved(state, pc, volatile, values, run, memo_limit):
    """``(accesses, edges, record)`` of one state, as :func:`certify` proves it."""
    run = dict(run)
    machine = run.pop("machine", None)
    more = {} if machine is None else {"machine": machine}
    how = {"max_cycles": run["max_cycles"], "inputs": run["inputs"], **more}
    staged = machine is None and memo_limit > QUICK
    shut = closure(state, pc, volatile, limit=QUICK if staged else memo_limit, **how)
    if staged and shut is None:
        found, shut = _beside(
            lambda: _flowed(state, pc, volatile, values, how),
            lambda: closure(state, pc, volatile, limit=memo_limit, **how),
        )
        if found is not None:
            return found
    entry = None if shut is None or shut.entry is None else [list(e) for e in shut.entry]
    driver = None if entry is None else [[a, s] for a, s in shut.driver]
    if machine is not None and values and shut is not None and _replayed_apart(machine, shut):
        shut = None
    if shut is None and machine is not None and machine.hosted():
        raise Unproven(f"play at ${pc:04X} needs its closure on a hosted machine")
    bare = {**run, "max_cycles": cap(machine, run["max_cycles"])}
    if shut is not None:
        record = {"how": "closure", "calls": shut.calls, "ok": True, "reads": []}
        if entry is not None:
            record.update(entry=entry, driver=driver)
        if values:
            record.update(_closed_values(state, pc, shut, volatile, bare["max_cycles"]))
        return shut.accesses, shut.edges, record
    ran = C.Calls(_flat(state), pc, max_cycles=bare["max_cycles"])
    far = machine is None and memo_limit > QUICK
    try:
        cert, verdict = certificate(
            state, pc, volatile, TAINT, calls=ran, segments=not far, **run, **more
        )
    except Dependent:
        raise
    except Unproven as e:
        found = None
        if far:
            wide = {"far": memo_limit, "beyond": 0 if values else None}
            found = _flowed(state, pc, volatile, values, how, **wide)
        if found is not None:
            return found
        if not isinstance(e, Segmenting):
            raise
        cert, verdict = certificate(state, pc, volatile, TAINT, calls=ran, **run, **more)
    acc = accesses(cert)
    record = {
        "how": "certificate",
        "calls": int(cert.calls),
        "feed": len(cert.feed),
        "ok": bool(verdict.ok),
        "reads": sorted({tuple(map(int, r)) for r in cert.reads}),
    }
    if entry is not None:
        record.update(entry=entry, driver=driver)
    if values:
        record.update(_valued(state, pc, cert, acc, volatile, bare, ran))
    return acc, list(map(tuple, cert.edges)), record


def _flowed(state, pc, volatile, values, how, **more):
    """``(accesses, edges, record)`` of one state by its flow (:func:`flowed`, `more` its
    ``far`` and ``beyond``), None where it has none or, with `values`, where its values are not
    had from it (:func:`_flow_values`)."""
    flow = flowed(state, pc, volatile, **how, **more)
    if flow is None:
        return None
    record = {"how": "flow", "route": flow.route, "calls": flow.calls, "ok": True, "reads": []}
    if values:
        got = _flow_values(state, pc, flow, volatile, how["max_cycles"], bool(more.get("far")))
        if got is None:
            return None
        record.update(got)
    return flow.accesses, flow.edges, record


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def _flow_values(state, pc, flow, volatile, max_cycles, open_=False):
    """The record entries of a state's cell values, scratch bytes and slots from its
    :class:`Flowed` `flow` (``how`` ``flow``), None where they are not had from it: a site's
    slots over the calls do not join to its accesses, or, unless `open_`, a cell is neither
    fed nor fetched only as an address and so is left open (docs/facts.md)."""
    mine = Facts(flow.accesses, _executed(pc, flow.edges), frozenset(flow.edges))
    loaded, stored, code = footprint(mine, state)
    mask = code & stored
    ran = C.Calls(_flat(state), pc, max_cycles=max_cycles)
    seen = valued(state, pc, flow.calls, mask, max_cycles=max_cycles, ran=ran)
    cells, left = _cells(seen, state, mask, flow.feed)
    if left and not open_:
        return None
    at, pairs, bad = slots(
        state, pc, flow.calls, stored, max_cycles=max_cycles, ran=ran, pairs=seen
    )
    if differ(at, mine.accesses, bad):
        return None
    if flow.route.startswith("fed"):
        dead, live = scratch(state, pc, flow, mine, volatile, max_cycles=max_cycles, calls=ran)
    else:
        cand = loaded & stored
        for lo, hi in exclude(volatile):
            cand[lo:hi] = False
        dead, live = stored_first(pc, mine, cand, stored)
    return _record(cells, "flow", left, dead, live, (at, pairs, "flow", sorted(bad)))


def _replayed_apart(machine, shut):
    """Whether the values of `shut`, a closure on `machine`, cannot be had by replaying its
    calls on flat RAM under the cap: a call read a device or stored to a control address, or
    the machine is hosted."""
    keys = [pc << 17 | store << 16 | a for (pc, store), at in shut.accesses.items() for a in at]
    return bool(shut.reads) or machine.hosted() or machine.writes_controls(keys)


def song_data(facts, image):
    """bool [65536]: the bytes the loads of `facts` read, minus those its stores may write,
    minus the bytes of its instructions in `image`."""
    loaded, stored, code = footprint(facts, image)
    return loaded & ~stored & ~code


def footprint(facts, image):
    """bool [65536] ``(loaded, stored, code)``: the bytes the loads and stores of `facts`
    take and those of its instructions in `image`."""
    loaded, stored, ran = (np.zeros(0x10000, bool) for _ in range(3))
    for (_, store), at in facts.accesses.items():
        (stored if store else loaded)[list(at)] = True
    ran[list(facts.executed)] = True
    code = instruction_bytes(np.frombuffer(_flat(image), np.uint8), ran)
    return loaded, stored, code


def runs(mask):
    """The inclusive ``[lo, hi]`` runs of bool [65536] `mask`, ascending."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(mask, np.int8), [0]))))
    return [[int(lo), int(hi) - 1] for lo, hi in zip(edges[::2], edges[1::2])]


#: Opcodes whose operand bytes form an address or a control transfer.
ADDRESSING = np.array([OPCODES[op][1] not in ("imm", "impl", "acc") for op in range(256)])


def _executed(pc, edges):
    """The instructions entry `pc` and `edges` ``(pc, next)`` name."""
    return frozenset({pc} | {a for a, _ in edges} | {b for _, b in edges})


def _closed_values(state, pc, shut, volatile, max_cycles):
    """The record entries of a state's cell values, scratch bytes and slots over the calls of
    its :class:`Closed` `shut` (``how`` ``closure``), which hold every call's."""
    mine = Facts(shut.accesses, _executed(pc, shut.edges))
    _, stored, code = footprint(mine, state)
    mask = code & stored
    ran = C.Calls(_flat(state), pc, max_cycles=max_cycles)
    seen = valued(state, pc, shut.calls, mask, max_cycles=max_cycles, ran=ran)
    got = _cells(seen, state, mask, ())[0]
    dead, live = scratch(state, pc, shut, mine, volatile, max_cycles=max_cycles, calls=ran)
    at, pairs, bad = slots(
        state, pc, shut.calls, stored, max_cycles=max_cycles, ran=ran, pairs=seen
    )
    left = differ(at, mine.accesses, bad)
    at, pairs = ({q: v for q, v in d.items() if q[0] not in left} for d in (at, pairs))
    return _record(got, "closure", [], dead, live, (at, pairs, "closure", sorted(left | set(bad))))


def _record(cells, how, left, dead, live, placed):
    """A state's record entries of its `cells` (``{addr: values}``, `how` proven, `left` open),
    scratch bytes `dead` and `live`, and `placed` ``(slots, pairs, how, open)``."""
    at, pairs, by, open_ = placed
    return {
        "slots": {_slot(q): sorted(v) for q, v in at.items()},
        "pairs": {_slot(q): sorted(map(list, v)) for q, v in pairs.items()},
        "slots_by": by,
        "slots_open": [f"{q:04x}" for q in open_],
        "cells": {f"{a:04x}": v for a, v in cells.items()},
        "cells_by": how,
        "cells_open": [f"{a:04x}" for a in left],
        "scratch": [f"{a:04x}" for a in dead],
        "live": [f"{a:04x}" for a in live],
    }


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _valued(state, pc, cert, acc, volatile, run, ran=None):
    """The record entries of a state's cell values, scratch bytes and slots, its accesses
    `acc`, `run` the keywords of :func:`certify` the replays take, `ran` the calls' census."""
    mine = Facts(acc, _executed(pc, cert.edges))
    passes = Passes(state, pc, cert, mine, **run, calls=ran)
    placed = slot_values(state, pc, cert, mine, **run, calls=ran, passes=passes)
    got, how, left = cell_values(state, pc, cert, mine, **run, passes=passes)
    dead, live = scratch(state, pc, cert, mine, volatile, max_cycles=run["max_cycles"], calls=ran)
    return _record(got, how, left, dead, live, placed)


class Passes:
    """The passes the value stages of a certificate share: :func:`valued` passes, one per
    number of calls where one observes what each stage asks of it, and the closure of its
    calls (:func:`_closed`), each run when first asked. The first pass over the certificate's
    calls runs the census of `calls` (a :class:`~.components.Calls` yet to run) along, and
    notes the values the bytes :meth:`stored` asks for hold."""

    # pylint: disable-next=too-many-arguments
    def __init__(
        self,
        image,
        pc,
        cert,
        facts,
        *,
        limit=LIMIT,
        max_cycles=MAX_CYCLES,
        inputs=(),
        calls=None,
    ):
        _, stored, code = footprint(facts, image)
        self.image, self.pc, self.cert, self.mask = image, pc, cert, code & stored
        self.run = {"limit": limit, "max_cycles": max_cycles, "inputs": inputs}
        self.got, self.shut, self.ran, self.store = {}, [], calls, None

    def valued(self, calls, cells=True, pairs=True):
        """A :class:`~jennings.devices.mpu6502.Valued` of the first `calls` calls with the
        fetches of the cells (where `cells`) and the pairs (where `pairs`)."""
        for (n, c, p), got in self.got.items():
            if n == calls and c >= cells and p >= pairs:
                return got
        mask = self.mask if cells else np.zeros(0x10000, bool)
        cycles = self.run["max_cycles"]
        first = calls == int(self.cert.calls) and not any(n == calls for n, _, _ in self.got)
        store = self.store if first else None
        got = valued(
            self.image,
            self.pc,
            calls,
            mask,
            max_cycles=cycles,
            pairs=pairs,
            ran=self.ran if first else None,
            stored=store,
        )
        self.got[(calls, cells, pairs)] = got
        return got

    def stored(self, mask):
        """:func:`stored_values` of bool `mask` over the certificate's calls, observed in the
        first pass over them where it has yet to run."""
        calls = int(self.cert.calls)
        if not any(n == calls for n, _, _ in self.got):
            self.store = mask
            return _stored_of(self.valued(calls).stored())
        cycles = self.run["max_cycles"]
        return stored_values(self.image, self.pc, calls, mask, max_cycles=cycles, ran=self.ran)

    def open_cells(self):
        """Whether the certificate's calls leave a cell open (:func:`cell_values`)."""
        got = self.valued(int(self.cert.calls))
        return bool(_cells(got, self.image, self.mask, self.cert.feed)[1])

    def closed(self):
        """:func:`_closed` of the certificate's calls."""
        if not self.shut:
            self.shut.append(_closed(self.image, self.cert, self.run["limit"], self.run["inputs"]))
        return self.shut[0]


#: Modes whose data access is an operand or pointer base and an index.
INDEXED = frozenset({"absx", "absy", "zpx", "zpy", "indx", "indy"})


def _per_op():
    """Per opcode: the data accesses the native core logs per execution (pointer bytes
    first), and whether its mode indexes or points."""
    n, ix = np.zeros(256, np.int64), np.zeros(256, bool)
    for op in range(256):
        mn, mode = OPCODES[op]
        data = 2 if mn in RMW_MNEMONICS else 1
        if mode in ("indx", "indy"):
            n[op] = 2 + data
        elif mode in ("zp", "zpx", "zpy", "abs", "absx", "absy"):
            n[op] = data
        ix[op] = mode in INDEXED
    return n, ix


N_ACC, INDEXES = _per_op()
#: Index masks by opcode: zero-page indexed modes wrap in the page.
WRAP = np.array([0xFF if OPCODES[op][1] in ("zpx", "zpy") else 0xFFFF for op in range(256)])
#: Opcodes of the ``(zp,X)`` mode: their pair is the pointer's address and the pointer.
POINTS_X = np.array([OPCODES[op][1] == "indx" for op in range(256)])


# pylint: disable-next=too-many-arguments
def slots(image, pc, calls, stored, *, max_cycles=MAX_CYCLES, ran=None, pairs=None):
    """``(slots, pairs, open)`` over `calls` calls of entry `pc` from the flat `image`:
    ``{(pc, store, i): addresses}`` by each access's place in its instruction (each class's
    first call run once, `ran` as :func:`classes`), ``{(pc, store, i): {(base, index)}}`` of
    the indexed and indirect data accesses (from `pairs`, a :func:`valued` of the calls, where
    given), and the instructions whose accesses no fixed count splits (opcode bytes `stored`
    may write)."""
    if pairs is None:
        pairs = valued(image, pc, calls, np.zeros(0x10000, bool), max_cycles=max_cycles)
    cen, n = classes(image, pc, calls, max_cycles, ran)
    _, k, b, bad = C.machine(_flat(image)).slot_calls(
        pc, 0, max_cycles, n, _flat(image), *SLOT_TABLES, census=cen
    )
    keys, bad = [np.frombuffer(k, np.uint64).astype(np.int64)], set(bad)
    b2, wrong = pairs.pairs()
    pairs = [np.frombuffer(b, np.uint64).astype(np.int64)]
    pairs.append(np.frombuffer(b2, np.uint64).astype(np.int64))
    bad.update(wrong)
    ran = np.unique(np.concatenate(keys)) >> 36
    bad |= {int(q) for q in ran if stored[q]}
    return _decoded(keys, bad, _address), _decoded(pairs, bad, _pair), sorted(bad)


#: The per-opcode tables :meth:`~jennings.devices.mpu6502.NativeMPU.slot_calls` places
#: accesses by.
SLOT_TABLES = (
    N_ACC.astype(np.uint8).tobytes(),
    INDEXES.astype(np.uint8).tobytes(),
    WRAP.tolist(),
    POINTS_X.astype(np.uint8).tobytes(),
)


def _replayed(run, calls, desc):
    """``run(n)`` over `calls` calls in chunks of at most :data:`~.components.CHUNK`, with a
    progress bar named `desc`."""
    with tqdm(total=calls, desc=desc, unit="call", leave=False, mininterval=1) as progress:
        done = 0
        while done < calls:
            n = min(C.CHUNK, calls - done)
            run(n)
            done += n
            progress.update(n)


def _address(k):
    """The address of a slot key."""
    return int(k & 0xFFFF)


def _pair(k):
    """``(base, index)`` of a pair key."""
    return int(k >> 16 & 0xFFFF), int(k & 0xFFFF)


def _decoded(keys, bad, value):
    """``{(pc, store, i): frozenset of value(key)}`` of encoded keys, `bad` instructions
    left out."""
    out = {}
    for k in np.unique(np.concatenate(keys)) if keys else ():
        q = (int(k >> 36), bool(k >> 35 & 1), int(k >> 32 & 7))
        if q[0] not in bad:
            out.setdefault(q, set()).add(value(k))
    return {q: frozenset(v) for q, v in sorted(out.items())}


def _closed(image, cert, limit, inputs):
    """The :func:`~jennings.coverage.certificate.closure` of `cert`'s calls from `image`, None
    where it does not close within `limit` calls on the certificate's accesses and edges."""
    shut = V.closure(_flat(image), cert, limit, inputs=inputs)
    return shut if shut.end == "closed" and not shut.accesses and not shut.edges else None


# pylint: disable-next=too-many-arguments
def slot_values(
    image,
    pc,
    cert,
    facts,
    *,
    limit=LIMIT,
    max_cycles=MAX_CYCLES,
    inputs=(),
    calls=None,
    passes=None,
):
    """``(slots, pairs, how, open)``: :func:`slots` over the certificate's calls where their
    addresses per site are the certified ones (``how`` ``certificate``), else over the
    closure's calls to the state's repeat (``closure``); the instructions left open. `calls`
    as :func:`classes` takes them; `passes`, :class:`Passes` shared with :func:`cell_values`."""
    stored = footprint(facts, image)[1]
    if calls is None:
        calls = C.Calls(_flat(image), pc, max_cycles=max_cycles)
    if passes is None:
        passes = Passes(image, pc, cert, facts, limit=limit, max_cycles=max_cycles, inputs=inputs)
    n = int(cert.calls)
    got = slots(image, pc, n, stored, max_cycles=max_cycles, ran=calls, pairs=passes.valued(n))
    left = differ(got[0], facts.accesses, got[2])
    if not left:
        return (*got[:2], "certificate", got[2])
    shut = passes.closed()
    if shut is not None:
        n = int(shut.calls)
        seen = passes.valued(n, cells=passes.open_cells())
        more = slots(image, pc, n, stored, max_cycles=max_cycles, ran=calls, pairs=seen)
        if not differ(more[0], facts.accesses, more[2]):
            return (*more[:2], "closure", more[2])
    kept = [{q: v for q, v in d.items() if q[0] not in left} for d in got[:2]]
    return (*kept, "certificate", sorted(left | set(got[2])))


def differ(got, known, bad):
    """The instructions but `bad` whose slots `got` do not join to their accesses `known`
    (``{(pc, store): addresses}``)."""
    joined = {}
    for (q, st, _), at in got.items():
        joined[(q, st)] = joined.get((q, st), frozenset()) | at
    return {q for (q, st), at in known.items() if q not in bad and joined.get((q, st)) != at}


def _slot(q):
    """The record key ``pc:store:i`` of slot ``(pc, store, i)``."""
    return f"{q[0]:04x}:{int(q[1])}:{q[2]}"


def _unslot(k):
    """Slot ``(pc, store, i)`` of record key ``pc:store:i``."""
    q, st, i = k.split(":")
    return int(q, 16), st == "1", int(i)


def slot_sets(facts):
    """``(slots, bases, state_slots, state_bases)`` of `facts` (certified with values):
    ``{(pc, store, i): frozenset}`` of addresses and of ``(base, index)`` over every start
    state, then per state its own; instructions any state leaves open are left out of all."""
    recs = facts.certificates
    shut = {int(q, 16) for r in recs for q in r.get("slots_open", ())}

    def kept(rec, name, value):
        return {
            _unslot(k): frozenset(map(value, v))
            for k, v in rec.get(name, {}).items()
            if int(k.split(":")[0], 16) not in shut
        }

    at = tuple(kept(r, "slots", int) for r in recs)
    per = tuple(kept(r, "pairs", tuple) for r in recs)
    return reduce(union, at, {}), reduce(union, per, {}), at, per


def scratch_set(facts):
    """frozenset of the bytes dead at entry in every call from every start state of `facts`
    (certified with values): stored and loaded, never loaded before a store in one call."""
    dead, live = set(), set()
    for rec in facts.certificates:
        dead.update(int(a, 16) for a in rec.get("scratch", ()))
        live.update(int(a, 16) for a in rec.get("live", ()))
    return frozenset(dead - live)


# pylint: disable-next=too-many-arguments,too-many-locals
def scratch(image, pc, cert, facts, volatile=(), *, max_cycles=MAX_CYCLES, calls=None):
    """``(dead, live)`` ascending: of the bytes `facts` both loads and stores (the stack page
    and `volatile` aside), those no call of `cert`'s from `image` loads before storing, and
    those some call does; each class's first call run once (`calls`, as :func:`classes`)."""
    loaded, stored, _ = footprint(facts, image)
    cand = loaded & stored
    for lo, hi in exclude(volatile):
        cand[lo:hi] = False
    early = np.zeros(0x10000, bool)
    cen, n = classes(image, pc, int(cert.calls), max_cycles, calls)
    _, acc, counts = C.machine(_flat(image)).class_accesses(cen, pc, 0, max_cycles, n)
    acc = acc.astype(np.int64)
    addr = acc & 0xFFFF
    keep = cand[addr]
    call = np.repeat(np.arange(len(counts), dtype=np.int64), counts.astype(np.int64))[keep]
    _, first = np.unique(call << 16 | addr[keep], return_index=True)
    early[addr[keep][first][(acc[keep][first] >> 16 & 1) == 0]] = True
    return np.flatnonzero(cand & ~early).tolist(), np.flatnonzero(cand & early).tolist()


def classes(image, pc, n, max_cycles=MAX_CYCLES, calls=None):
    """``(census, classes)`` of :func:`census` over `n` calls of entry `pc` from the flat
    `image` (`calls` a :class:`~.components.Calls` of them to run on, None for a new one);
    raises :class:`Unproven` where a call does not return."""
    if calls is None:
        calls = C.Calls(_flat(image), pc, max_cycles=max_cycles)
    cen, k = census(calls, n)
    if cen is None:
        raise Unproven(f"play at ${pc:04X}: a call of {n} does not return")
    return cen, k


def cell_sets(facts):
    """``{addr: sorted values}`` of the cells over every start state of `facts` (certified
    with values), None where a state's record has none or leaves a cell open."""
    out = {}
    for rec in facts.certificates:
        if "cells" not in rec or rec["cells_open"]:
            return None
        for a, v in rec["cells"].items():
            out.setdefault(int(a, 16), set()).update(v)
    return {a: sorted(v) for a, v in sorted(out.items())}


def fetches(image, pc, calls, mask, *, max_cycles=MAX_CYCLES):
    """``(addr, value, operand)`` arrays: each fetch, over `calls` calls of entry `pc` from the
    flat `image`, of a byte of bool `mask` as an executed instruction's opcode or operand,
    the value it held then, and whether it formed an address or transfer."""
    m = C.machine(_flat(image))
    cells = np.asarray(mask, np.uint8).tobytes()
    held = [_flat(image)]
    out = ([], [], [])

    def run(n):
        stop, a, v, o, held[0] = m.fetch_calls(pc, 0, max_cycles, n, cells, held[0], *FETCH_TABLES)
        if a:
            out[0].append(np.frombuffer(a, np.uint16).astype(np.int64))
            out[1].append(np.frombuffer(v, np.uint8).copy())
            out[2].append(np.frombuffer(o, np.uint8).astype(bool))
        return stop

    _replayed(run, calls, "fetches")
    return tuple(np.concatenate(x) if x else np.zeros(0, np.int64) for x in out)


#: The per-opcode tables :meth:`~jennings.devices.mpu6502.NativeMPU.fetch_calls` reads
#: operand bytes by: instruction length and whether they form an address or transfer.
FETCH_TABLES = (LENGTH.astype(np.uint8).tobytes(), ADDRESSING.astype(np.uint8).tobytes())


# pylint: disable-next=too-many-arguments
def cell_values(
    image, pc, cert, facts, *, limit=LIMIT, max_cycles=MAX_CYCLES, inputs=(), passes=None
):
    """``(values, how, unproven)`` of the cells of `facts` in `image`, its run instructions'
    bytes its stores may write: ``{addr: sorted values}`` held when fetched, start value
    included; ``how`` the run proving them (``certificate``, ``closure``); those left open.
    `passes`, :class:`Passes` shared with :func:`slot_values`."""
    if passes is None:
        passes = Passes(image, pc, cert, facts, limit=limit, max_cycles=max_cycles, inputs=inputs)
    mask = passes.mask
    values, open_ = _cells(passes.valued(int(cert.calls)), image, mask, cert.feed)
    values = {a: list(v) for a, v in widened(values, getattr(cert, "masks", ())).items()}
    if not open_:
        return values, "certificate", []
    shut = passes.closed()
    if shut is None:
        return values, "certificate", open_
    values, _ = _cells(passes.valued(int(shut.calls), pairs=False), image, mask, ())
    return values, "closure", []


# pylint: disable-next=too-many-arguments
def valued(image, pc, calls, mask, *, max_cycles=MAX_CYCLES, ran=None, pairs=True, stored=None):
    """The :class:`~jennings.devices.mpu6502.Valued` of one pass over `calls` calls of entry
    `pc` from the flat `image`: the fetches of the cells of bool `mask`, with `pairs` every
    call's pairs and, where given, the values the bytes of bool `stored` hold
    (:func:`stored_values`); `ran`, a :class:`~.components.Calls` of the entry yet to run, has
    its census run along."""
    flat = _flat(image)
    cells = np.asarray(mask, np.uint8).tobytes()
    got = Valued(cells, flat, *FETCH_TABLES, flat, *SLOT_TABLES, pairs)
    if stored is not None:
        got.store(np.asarray(stored, np.uint8).tobytes(), flat)
    _pass(
        flat,
        calls,
        ran,
        max_cycles,
        "values",
        lambda m, n, cen: m.value_calls(got, pc, 0, max_cycles, n, cen),
    )
    return got


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _pass(flat, calls, ran, max_cycles, desc, run):
    """``run(machine, n, census)`` over `calls` calls from the flat image: on `ran`'s machine
    with its census run along where `ran` is a :class:`~.components.Calls` yet to run plainly
    (a call that does not return then fails it), else on a machine of its own without one."""
    plain = {"acc": 0, "max_cycles": max_cycles, "remap": None}
    if ran is None or ran.calls or ran.failed is not None or ran.kw != plain:
        m = C.machine(flat)
        _replayed(lambda n: run(m, n, None), calls, desc)
        return
    try:
        C.drive(lambda n: run(ran.machine, n, ran.census), calls, desc)
    except RuntimeError as e:
        ran.failed = e


# pylint: disable-next=too-many-arguments
def stored_values(image, pc, calls, mask, *, max_cycles=MAX_CYCLES, ran=None):
    """``{addr: values}`` ascending: each byte of bool `mask` with the value it holds in the
    flat `image` and every value a write of `calls` calls of entry `pc` from it stores there,
    observed in one native pass (:class:`~jennings.devices.mpu6502.Stored`); `ran`, a
    :class:`~.components.Calls` of the entry yet to run, has its census run along."""
    flat = _flat(image)
    got = Stored(np.asarray(mask, np.uint8).tobytes(), flat)
    _pass(
        flat,
        calls,
        ran,
        max_cycles,
        "stored",
        lambda m, n, cen: m.stored_calls(got, pc, 0, max_cycles, n, cen),
    )
    return _stored_of(got.values())


def _stored_of(got):
    """``{addr: values}`` of the ``(cells, values)`` of a native ``Stored``."""
    cells, bits = got
    bits = np.unpackbits(np.frombuffer(bits, np.uint8), bitorder="little").reshape(-1, 256)
    return {
        a: tuple(np.flatnonzero(b).tolist())
        for a, b in zip(np.frombuffer(cells, np.uint16).tolist(), bits)
    }


# pylint: disable-next=too-many-arguments
def data_values(
    image, pc, cert, facts, volatile=(), *, max_cycles=MAX_CYCLES, calls=None, passes=None
):
    """``(values, open)``: of the bytes the stores of `facts` take, the stack page, `volatile`
    and the bytes of its run instructions in `image` no load of it reads aside, those in
    `cert`'s feed with every value they hold over its calls (:func:`stored_values`, `calls`
    its `ran`; in the first pass of `passes`, a :class:`Passes`, where given), and the others
    ascending."""
    loaded, data, code = footprint(facts, image)
    data &= ~code | loaded
    for lo, hi in exclude(volatile):
        data[lo:hi] = False
    feed = np.zeros(0x10000, bool)
    feed[[f for f in cert.feed if f < 0x10000]] = True
    if passes is None:
        values = stored_values(
            image, pc, int(cert.calls), data & feed, max_cycles=max_cycles, ran=calls
        )
    else:
        values = passes.stored(data & feed)
    return widened(values, getattr(cert, "masks", ())), np.flatnonzero(data & ~feed).tolist()


def widened(values, masks):
    """``values`` (``{addr: values}``) with each of ``masks``' locations (``(loc, mask)``,
    only the bits of ``mask`` certified) holding every byte that agrees with one of its values
    on those bits: the calls bound no other bit."""
    out = dict(values)
    for loc, mask in masks:
        if loc in out:
            seen = {v & mask for v in out[loc]}
            out[loc] = tuple(v for v in range(256) if v & mask in seen)
    return out


def _cells(got, image, mask, feed):
    """``(values, open)`` of the cells of bool `mask` from :func:`valued` `got`: each cell's
    values, start value included, and those a certificate of `feed` leaves unbounded (outside
    the feed, fetched other than as an address)."""
    cells, bits, fetched, other = got.cells()
    cells = np.frombuffer(cells, np.uint16).tolist()
    bits = np.unpackbits(np.frombuffer(bits, np.uint8), bitorder="little").reshape(-1, 256)
    start = np.frombuffer(_flat(image), np.uint8)
    fed = {f for f in feed if f < 0x10000}
    values, open_ = {}, []
    for i, addr in enumerate(cells):
        values[addr] = sorted({int(start[addr]), *np.flatnonzero(bits[i]).tolist()})
        if addr not in fed and not (fetched[i] and not other[i]):
            open_.append(addr)
    return values, open_
