"""Run facts of a repeatedly called entry from each start state, proven by a verified
certificate with every load of I/O an input: accesses, edges, self-modified cell values,
scratch bytes and access slots (docs/facts.md).
"""

import dataclasses
from dataclasses import dataclass, field

import numpy as np
from tqdm import tqdm

from jennings.coverage import certificate as V
from jennings.coverage import components as C
from jennings.coverage.cfg import instruction_bytes
from jennings.decoding import LENGTH
from jennings.isa import RMW_MNEMONICS
from jennings.opcodes import OPCODES

#: The calls a certificate or closure may cover at most.
LIMIT = 2_000_000
#: The cycles one call may take.
MAX_CYCLES = 10_000_000
#: The I/O range as jennings takes ranges, every load of it an input.
IO = ((C.IO.start, C.IO.stop),)
#: How :func:`certify` has ``verify`` taint the calls: every call, each from its own entry.
TAINT = "calls"
#: What a certified fact rests on, beside the check itself.
ASSUMED = (
    "the native 6502 core is the machine and its flow tables name every input of each output",
    "every load of I/O is an input whose value steers only hardware writes",
    "no excluded location (the stack page, the volatile ranges) carries state",
    "the host calls the entry with A = 0 only",
)
#: The :class:`Facts` fields :func:`slot_sets` gives.
SLOTS = ("slots", "bases", "state_slots", "state_bases")


@dataclass(frozen=True)
class Facts:
    """The accesses, instructions and edges of an entry's calls from its start states.

    ``accesses`` ``{(pc, store): frozenset}``; ``proven`` ``{pc: how}``; ``certificates`` each
    state's JSON-ready record; ``states`` each state's own ``accesses``. :func:`certify` with
    ``values`` sets the rest, each None where unproven (fields in docs/facts.md).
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


class Unproven(RuntimeError):
    """A run fact asked for that no verified certificate proves."""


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


def certificate(
    image, pc, volatile=(), taint=None, *, limit=LIMIT, max_cycles=MAX_CYCLES, inputs=IO
):
    """(certificate, verdict) of entry `pc` called again and again with ``A = 0`` from the
    flat `image`, every load of `inputs` an input; :class:`Unproven` where there is no cover
    point within `limit` calls or the verdict is not clean."""
    image = _flat(image)
    try:
        cert = V.certify(
            image, pc, limit, max_cycles=max_cycles, exclude=exclude(volatile), inputs=inputs
        )
    except RuntimeError as e:
        raise Unproven(f"play at ${pc:04X} is not certified: {e}") from e
    if isinstance(cert, V.Open):
        raise Unproven(f"play at ${pc:04X} has no cover point within {limit} calls")
    verdict = V.verify(image, cert, **({} if taint is None else {"taint": taint}))
    if verdict.dependent:
        raise Dependent(pc, verdict.dependent)
    if not verdict.ok:
        raise Unproven(f"play at ${pc:04X}: {verdict.failed}")
    if verdict.assumed:
        held = " ".join(C.location(a) for a in verdict.assumed)
        raise Unproven(f"play at ${pc:04X} assumes {held} hold what flat RAM holds")
    return cert, verdict


def accesses(cert):
    """``{(pc, store): frozenset of addresses}`` of a certificate's accesses."""
    out = {}
    for (q, kind), at in cert.accesses.items():
        key = (q, kind == C.STORE)
        out[key] = out.get(key, frozenset()) | frozenset(at)
    return out


def certify(
    states,
    pc,
    volatile=(),
    values=False,
    *,
    limit=LIMIT,
    max_cycles=MAX_CYCLES,
    inputs=IO,
    assumed=ASSUMED,
):
    """The :class:`Facts` of entry `pc` from each of `states` (flat images, in order), each
    proven by :func:`certificate`; with `values`, each state's record holds its cells, scratch
    and slots, and ``cells`` (None where a state leaves one open), ``scratch`` and
    :data:`SLOTS` join them."""
    run = {"limit": limit, "max_cycles": max_cycles, "inputs": inputs}
    own, edges, records = {}, set(), {}
    for state in tqdm(sorted({bytes(s) for s in states}), desc="certify", unit="state"):
        cert, verdict = certificate(state, pc, volatile, TAINT, **run)
        own[state] = accesses(cert)
        edges.update(map(tuple, cert.edges))
        records[state] = {
            "calls": int(cert.calls),
            "feed": len(cert.feed),
            "ok": bool(verdict.ok),
            "reads": sorted({tuple(map(int, r)) for r in cert.reads}),
        }
        if values:
            records[state].update(_valued(state, pc, cert, own[state], volatile, run))
    per = tuple(own[bytes(s)] for s in states)
    facts = Facts(
        _joined(per),
        _executed(pc, edges),
        frozenset(edges),
        {pc: "certificate"},
        tuple(records[bytes(s)] for s in states),
        per,
        tuple(assumed),
    )
    if not values:
        return facts
    sets = cell_sets(facts)
    return dataclasses.replace(
        facts,
        cells=None if sets is None else {a: tuple(v) for a, v in sets.items()},
        scratch=scratch_set(facts),
        **dict(zip(SLOTS, slot_sets(facts))),
    )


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


def _valued(state, pc, cert, acc, volatile, run):
    """The record entries of a state's cell values, scratch bytes and slots, its accesses
    `acc`, `run` the keywords of :func:`certify` the replays take."""
    mine = Facts(acc, _executed(pc, cert.edges))
    got, how, left = cell_values(state, pc, cert, mine, **run)
    dead, live = scratch(state, pc, cert, mine, volatile, max_cycles=run["max_cycles"])
    at, pairs, by, open_ = slot_values(state, pc, cert, mine, **run)
    return {
        "slots": {_slot(q): sorted(v) for q, v in at.items()},
        "pairs": {_slot(q): sorted(map(list, v)) for q, v in pairs.items()},
        "slots_by": by,
        "slots_open": [f"{q:04x}" for q in open_],
        "cells": {f"{a:04x}": v for a, v in got.items()},
        "cells_by": how,
        "cells_open": [f"{a:04x}" for a in left],
        "scratch": [f"{a:04x}" for a in dead],
        "live": [f"{a:04x}" for a in live],
    }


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


def slots(image, pc, calls, stored, *, max_cycles=MAX_CYCLES):
    """``(slots, pairs, open)`` over `calls` calls of entry `pc` from the flat `image`:
    ``{(pc, store, i): addresses}`` by each access's place in its instruction,
    ``{(pc, store, i): {(base, index)}}`` of the indexed and indirect data accesses, and the
    instructions whose accesses no fixed count splits (opcode bytes `stored` may write)."""
    m = C.machine(_flat(image))
    mem = np.frombuffer(_flat(image), np.uint8)
    keys, pairs, bad = [], [], set()
    for _ in tqdm(range(calls), desc="slots", unit="call", leave=False):
        _, log, bases = m.run_to_rts_accesses(pc, 0, max_cycles, None, True)
        k, b, wrong = split_log(np.asarray(log, np.int64), np.asarray(bases, np.int64), mem)
        keys.append(k)
        pairs.append(b)
        bad.update(wrong)
    ran = np.unique(np.concatenate(keys)) >> 36 if keys else np.zeros(0, np.int64)
    bad |= {int(q) for q in ran if stored[q]}
    return _decoded(keys, bad, _address), _decoded(pairs, bad, _pair), sorted(bad)


def _places(pcs, n):
    """(whether each access of a log of instructions `pcs` lies in a run of its instruction
    that its count per execution `n` splits, its place in its execution)."""
    start = np.flatnonzero(np.r_[True, pcs[1:] != pcs[:-1]])
    length = np.diff(np.r_[start, pcs.size])
    run = np.repeat(np.arange(start.size), length)
    whole = (n[start] > 0) & (length % np.maximum(n[start], 1) == 0)
    pos = np.arange(pcs.size) - start[run]
    ok = whole[run]
    return ok, np.where(ok, pos % np.maximum(n, 1), 0)


def split_log(log, bases, mem):
    """(slot keys ``pc << 36 | store << 35 | i << 32 | addr``, pair keys with the address
    replaced by ``base << 16 | index``, pcs left open) of one call's access log and the
    core's bases; code `mem`."""
    if not log.size:
        return log, log, []
    pcs, addr = log >> 17, log & 0xFFFF
    op = mem[pcs].astype(np.int64)
    ok, i = _places(pcs, N_ACC[op])
    key = pcs << 36 | (log >> 16 & 1) << 35 | i << 32
    data = ok & INDEXES[op] & (i >= np.where(N_ACC[op] >= 3, 2, 0))
    first = addr[np.where(ok, np.arange(log.size) - i, 0)]
    indx = POINTS_X[op]
    base = np.where(indx, first, bases)
    index = np.where(indx, addr, (addr - bases) & WRAP[op])
    pair = key[data] | base[data] << 16 | index[data]
    return (key | addr)[ok], pair, np.unique(pcs[~ok]).tolist()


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


def slot_values(image, pc, cert, facts, *, limit=LIMIT, max_cycles=MAX_CYCLES, inputs=IO):
    """``(slots, pairs, how, open)``: :func:`slots` over the certificate's calls where their
    addresses per site are the certified ones (``how`` ``certificate``), else over the
    closure's calls to the state's repeat (``closure``); the instructions left open."""
    stored = footprint(facts, image)[1]
    got = slots(image, pc, int(cert.calls), stored, max_cycles=max_cycles)
    left = differ(got[0], facts.accesses, got[2])
    if not left:
        return (*got[:2], "certificate", got[2])
    shut = _closed(image, cert, limit, inputs)
    if shut is not None:
        more = slots(image, pc, int(shut.calls), stored, max_cycles=max_cycles)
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
    return _joined(at), _joined(per), at, per


def _joined(dicts):
    """``{key: frozenset}`` of `dicts` joined key by key."""
    out = {}
    for d in dicts:
        for q, v in d.items():
            out[q] = out.get(q, frozenset()) | v
    return out


def scratch_set(facts):
    """frozenset of the bytes dead at entry in every call from every start state of `facts`
    (certified with values): stored and loaded, never loaded before a store in one call."""
    dead, live = set(), set()
    for rec in facts.certificates:
        dead.update(int(a, 16) for a in rec.get("scratch", ()))
        live.update(int(a, 16) for a in rec.get("live", ()))
    return frozenset(dead - live)


def scratch(image, pc, cert, facts, volatile=(), *, max_cycles=MAX_CYCLES):
    """``(dead, live)`` ascending: of the bytes `facts` both loads and stores (the stack page
    and `volatile` aside), those no call of `cert`'s from `image` loads before storing, and
    those some call does."""
    loaded, stored, _ = footprint(facts, image)
    cand = loaded & stored
    for lo, hi in exclude(volatile):
        cand[lo:hi] = False
    early = np.zeros(0x10000, bool)
    m = C.machine(_flat(image))
    for _ in tqdm(range(int(cert.calls)), desc="scratch", unit="call", leave=False):
        _, acc = m.run_to_rts_accesses(pc, 0, max_cycles)
        acc = np.asarray(acc, np.int64)
        addr = acc & 0xFFFF
        keep = cand[addr]
        a, first = np.unique(addr[keep], return_index=True)
        early[a[(acc[keep][first] >> 16 & 1) == 0]] = True
    return np.flatnonzero(cand & ~early).tolist(), np.flatnonzero(cand & early).tolist()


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


#: The instructions :func:`fetches` traces before it resolves their fetches together.
BATCH = 1 << 20


def fetches(image, pc, calls, mask, *, max_cycles=MAX_CYCLES):
    """``(addr, value, operand)`` arrays: each fetch, over `calls` calls of entry `pc` from the
    flat `image`, of a byte of bool `mask` as an executed instruction's opcode or operand,
    the value it held then, and whether it formed an address or transfer."""
    m = C.machine(_flat(image))
    held = np.frombuffer(_flat(image), np.uint8).copy()
    writes = []
    m.memory.subscribe_to_write(np.flatnonzero(mask).tolist(), _logger(m, writes))
    out = ([], [], [])
    traces, starts, size = [], [], 0
    for i in tqdm(range(calls), desc="fetches", unit="call", leave=False):
        starts.append((m.steps, len(writes)))
        traces.append(np.asarray(m.run_to_rts_traced(pc, 0, max_cycles).pc, np.int64))
        size += traces[-1].size
        if size >= BATCH or i == calls - 1:
            _calls(traces, np.array(starts, np.int64), held, mask, writes, out)
            traces, starts, size = [], [], 0
            writes.clear()
    return tuple(np.concatenate(x) if x else np.zeros(0, np.int64) for x in out)


def _logger(m, writes):
    """A write callback logging ``(instruction index, address, value)`` of `m` to `writes`."""

    def log(addr, value):
        writes.append((m.steps, addr, value))

    return log


def _calls(traces, starts, held, mask, writes, out):
    """Add consecutive calls' fetches of `mask` bytes to `out`, call by call, `held` the cells'
    values at the first's entry (left at the last's return), `traces` each call's pcs,
    `starts` each call's ``(instruction index, writes before)``, `writes` as :func:`_logger`."""
    lens = np.array([t.size for t in traces], np.int64)
    off = np.r_[0, np.cumsum(lens)]
    pcs = np.concatenate(traces) if traces else np.zeros(0, np.int64)
    call = np.repeat(np.arange(lens.size), lens)
    times = 2 * np.arange(pcs.size)
    w = np.array(writes, np.int64).reshape(-1, 3)
    of = np.searchsorted(starts[:, 1], np.arange(len(w)), "right") - 1
    rel = np.clip(w[:, 0] - starts[of, 0], -1, lens[of] - 1)
    w = _writes(w[:, 1], 2 * (off[of] + rel) + 1, w[:, 2], 2 * pcs.size + 2)
    ops, got = None, []
    for j in range(3):
        at = (pcs + j) & 0xFFFF
        hit = mask[at]
        if j and hit.any():
            if ops is None:
                ops = _held(pcs, times, held, mask, w)
            hit &= LENGTH[ops] > j
        if not hit.any():
            continue
        kind = ADDRESSING[ops[hit]] if j else np.zeros(int(hit.sum()), bool)
        got.append((call[hit] * 3 + j, at[hit], _held(at[hit], times[hit], held, mask, w), kind))
    if got:
        order = np.argsort(np.concatenate([g[0] for g in got]), kind="stable")
        for k in range(3):
            out[k].append(np.concatenate([g[k + 1] for g in got])[order])
    if w is not None:
        _, addr, last, value, _ = w
        end = np.r_[addr[1:] != addr[:-1], True]
        held[addr[end]] = value[last[end]]


def _writes(addr, times, value, span):
    """Writes of `value` to `addr` at `times` (each below `span`; later in the list wins at
    one time) sorted by address then time: ``(keys, address, last, value, span)``, ``last``
    the latest write so far of its address; None where there are none."""
    if not addr.size:
        return None
    order = np.lexsort((times, addr))
    addr = addr[order]
    group = np.r_[0, np.cumsum(addr[1:] != addr[:-1])]
    last = np.maximum.accumulate(order + group * addr.size) - group * addr.size
    return addr * span + times[order], addr, last, value, span


def _held(at, times, held, mask, w):
    """The byte at each of `at` as fetched at `times`: `held` where it is no cell of `mask` or
    no write of `w` (:func:`_writes`) is at an earlier time, else the latest."""
    v = held[at].copy()
    if w is None:
        return v
    keys, addr, last, value, span = w
    pos = np.searchsorted(keys, at * span + times) - 1
    hit = mask[at] & (pos >= 0)
    hit[hit] = addr[pos[hit]] == at[hit]
    v[hit] = value[last[pos[hit]]]
    return v


def cell_values(image, pc, cert, facts, *, limit=LIMIT, max_cycles=MAX_CYCLES, inputs=IO):
    """``(values, how, unproven)`` of the cells of `facts` in `image`, its run instructions'
    bytes its stores may write: ``{addr: sorted values}`` held when fetched, start value
    included; ``how`` the run proving them (``certificate``, ``closure``); those left open."""
    _, stored, code = footprint(facts, image)
    mask = code & stored
    values, open_ = _values(image, pc, int(cert.calls), mask, cert.feed, max_cycles)
    if not open_:
        return values, "certificate", []
    shut = _closed(image, cert, limit, inputs)
    if shut is None:
        return values, "certificate", open_
    values, _ = _values(image, pc, int(shut.calls), mask, (), max_cycles)
    return values, "closure", []


def _values(image, pc, calls, mask, feed, max_cycles):
    """``(values, open)`` over `calls` calls: each cell's values and those a certificate of
    `feed` leaves unbounded (outside the feed, fetched other than as an address)."""
    a, v, operand = fetches(image, pc, calls, mask, max_cycles=max_cycles)
    start = np.frombuffer(_flat(image), np.uint8)
    fed = {f for f in feed if f < 0x10000}
    values, open_ = {}, []
    for addr in np.flatnonzero(mask).tolist():
        sel = a == addr
        values[addr] = sorted({int(start[addr]), *v[sel].tolist()})
        if addr not in fed and not (sel.any() and operand[sel].all()):
            open_.append(addr)
    return values, open_
