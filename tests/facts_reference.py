"""Test-only references for jennings.coverage.facts' native replays: the numpy path that
batched calls' fetches and split each call's access log, the per-call loop before it, and
the separate native replays the one pass (``facts.valued``) replaced."""

import numpy as np
from tqdm import tqdm

from jennings.coverage import components as C
from jennings.coverage import facts as F
from jennings.coverage.facts import (
    ADDRESSING,
    INDEXES,
    LENGTH,
    MAX_CYCLES,
    N_ACC,
    POINTS_X,
    WRAP,
    _address,
    _decoded,
    _flat,
    _pair,
)


def scratch(image, pc, calls, cand, *, max_cycles=MAX_CYCLES):
    """``(dead, live)`` of the bytes of bool [65536] `cand` over `calls` calls of entry `pc`
    from the flat `image`, call by call: never loaded before a store in a call, and loaded
    first in some call."""
    early = np.zeros(0x10000, bool)
    m = C.machine(_flat(image))
    for _ in range(calls):
        _, acc = m.run_to_rts_accesses(pc, 0, max_cycles)
        acc = np.asarray(acc, np.int64)
        addr = acc & 0xFFFF
        keep = cand[addr]
        a, first = np.unique(addr[keep], return_index=True)
        early[a[(acc[keep][first] >> 16 & 1) == 0]] = True
    return np.flatnonzero(cand & ~early).tolist(), np.flatnonzero(cand & early).tolist()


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


def places(pcs, n):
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
    ok, i = places(pcs, N_ACC[op])
    key = pcs << 36 | (log >> 16 & 1) << 35 | i << 32
    data = ok & INDEXES[op] & (i >= np.where(N_ACC[op] >= 3, 2, 0))
    first = addr[np.where(ok, np.arange(log.size) - i, 0)]
    indx = POINTS_X[op]
    base = np.where(indx, first, bases)
    index = np.where(indx, addr, (addr - bases) & WRAP[op])
    pair = key[data] | base[data] << 16 | index[data]
    return (key | addr)[ok], pair, np.unique(pcs[~ok]).tolist()


#: The instructions :func:`fetches` traces before it resolves their fetches together.
BATCH = 1 << 20


def fetches(image, pc, calls, mask, *, max_cycles=MAX_CYCLES):
    """``(addr, value, operand)`` arrays: each fetch, over `calls` calls of entry `pc` from the
    flat `image`, of a byte of bool `mask` as an executed instruction's opcode or operand,
    the value it held then, and whether it formed an address or transfer."""
    m = C.machine(_flat(image))
    held = np.frombuffer(_flat(image), np.uint8).copy()
    writes = []
    m.memory.subscribe_to_write(np.flatnonzero(mask).tolist(), logger(m, writes))
    out = ([], [], [])
    traces, starts, size = [], [], 0
    for i in tqdm(range(calls), desc="fetches", unit="call", leave=False):
        starts.append((m.steps, len(writes)))
        traces.append(np.asarray(m.run_to_rts_traced(pc, 0, max_cycles).pc, np.int64))
        size += traces[-1].size
        if size >= BATCH or i == calls - 1:
            calls_batched(traces, np.array(starts, np.int64), held, mask, writes, out)
            traces, starts, size = [], [], 0
            writes.clear()
    return tuple(np.concatenate(x) if x else np.zeros(0, np.int64) for x in out)


def logger(m, writes):
    """A write callback logging ``(instruction index, address, value)`` of `m` to `writes`."""

    def log(addr, value):
        writes.append((m.steps, addr, value))

    return log


def calls_batched(traces, starts, held, mask, writes, out):
    """Add consecutive calls' fetches of `mask` bytes to `out`, call by call, `held` the cells'
    values at the first's entry (left at the last's return), `traces` each call's pcs,
    `starts` each call's ``(instruction index, writes before)``, `writes` as :func:`logger`."""
    lens = np.array([t.size for t in traces], np.int64)
    off = np.r_[0, np.cumsum(lens)]
    pcs = np.concatenate(traces) if traces else np.zeros(0, np.int64)
    call = np.repeat(np.arange(lens.size), lens)
    times = 2 * np.arange(pcs.size)
    w = np.array(writes, np.int64).reshape(-1, 3)
    of = np.searchsorted(starts[:, 1], np.arange(len(w)), "right") - 1
    rel = np.clip(w[:, 0] - starts[of, 0], -1, lens[of] - 1)
    w = writes_sorted(w[:, 1], 2 * (off[of] + rel) + 1, w[:, 2], 2 * pcs.size + 2)
    ops, got = None, []
    for j in range(3):
        at = (pcs + j) & 0xFFFF
        hit = mask[at]
        if j and hit.any():
            if ops is None:
                ops = held_sorted(pcs, times, held, mask, w)
            hit &= LENGTH[ops] > j
        if not hit.any():
            continue
        kind = ADDRESSING[ops[hit]] if j else np.zeros(int(hit.sum()), bool)
        got.append(
            (call[hit] * 3 + j, at[hit], held_sorted(at[hit], times[hit], held, mask, w), kind)
        )
    if got:
        order = np.argsort(np.concatenate([g[0] for g in got]), kind="stable")
        for k in range(3):
            out[k].append(np.concatenate([g[k + 1] for g in got])[order])
    if w is not None:
        _, addr, last, value, _ = w
        end = np.r_[addr[1:] != addr[:-1], True]
        held[addr[end]] = value[last[end]]


def writes_sorted(addr, times, value, span):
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


def held_sorted(at, times, held, mask, w):
    """The byte at each of `at` as fetched at `times`: `held` where it is no cell of `mask` or
    no write of `w` (:func:`writes_sorted`) is at an earlier time, else the latest."""
    v = held[at].copy()
    if w is None:
        return v
    keys, addr, last, value, span = w
    pos = np.searchsorted(keys, at * span + times) - 1
    hit = mask[at] & (pos >= 0)
    hit[hit] = addr[pos[hit]] == at[hit]
    v[hit] = value[last[pos[hit]]]
    return v


def held_per_write(at, steps, held, mask, w):
    """The byte at each of `at` fetched at `steps` by a loop over each write `w`: the latest
    earlier write of a cell of `mask` wins, else `held`."""
    v = held[at].copy()
    cell = mask[at]
    for step, addr, value in w:
        v[cell & (at == addr) & (steps > step)] = value
    return v


def call_per_write(pcs, base, held, mask, writes, out):
    """One call's fetches of `mask` bytes added to `out` by :func:`held_per_write`, `held`
    left as the call leaves it."""
    steps = base + np.arange(len(pcs))
    w = np.array(writes, np.int64).reshape(-1, 3)
    ops = None
    for j in range(3):
        at = (pcs + j) & 0xFFFF
        hit = mask[at]
        if j and hit.any():
            ops = held_per_write(pcs, steps, held, mask, w)
            hit &= LENGTH[ops] > j
        if not hit.any():
            continue
        out[0].append(at[hit])
        out[1].append(held_per_write(at[hit], steps[hit], held, mask, w))
        out[2].append(ADDRESSING[ops[hit]] if j else np.zeros(int(hit.sum()), bool))
    for _, addr, value in w:
        held[addr] = value


def fetches_per_call(image, pc, calls, mask, max_cycles=MAX_CYCLES):
    """:func:`fetches` call by call over :func:`call_per_write`."""
    m = C.machine(_flat(image))
    held = np.frombuffer(_flat(image), np.uint8).copy()
    writes = []
    m.memory.subscribe_to_write(np.flatnonzero(mask).tolist(), logger(m, writes))
    out = ([], [], [])
    for _ in range(calls):
        base = m.steps
        writes.clear()
        trace = m.run_to_rts_traced(pc, 0, max_cycles)
        call_per_write(np.asarray(trace.pc, np.int64), base, held, mask, writes, out)
    return tuple(np.concatenate(x) if x else np.zeros(0, np.int64) for x in out)


def values_separately(image, pc, calls, mask, feed, max_cycles=MAX_CYCLES):
    """``(values, open)`` of the cells of bool `mask` over `calls` calls from the fetches'
    own replay (``facts.fetches``): each cell's values and those a certificate of `feed` leaves
    unbounded."""
    a, v, operand = F.fetches(image, pc, calls, mask, max_cycles=max_cycles)
    start = np.frombuffer(_flat(image), np.uint8)
    fed = {f for f in feed if f < 0x10000}
    values, open_ = {}, []
    for addr in np.flatnonzero(mask).tolist():
        sel = a == addr
        values[addr] = sorted({int(start[addr]), *v[sel].tolist()})
        if addr not in fed and not (sel.any() and operand[sel].all()):
            open_.append(addr)
    return values, open_


class Pairs:
    """The pairs of `calls` calls from a replay of their own (``slot_calls`` with
    ``pairs_only``, chunk by chunk), answering ``pairs()`` as ``facts.valued`` does."""

    def __init__(self, image, pc, calls, max_cycles=MAX_CYCLES):
        flat, self.keys, self.open = _flat(image), [], set()
        m = C.machine(flat)

        def run(n):
            stop, _, b, wrong = m.slot_calls(
                pc, 0, max_cycles, n, flat, *F.SLOT_TABLES, pairs_only=True
            )
            self.keys.append(np.frombuffer(b, np.uint64))
            self.open.update(wrong)
            return stop

        F._replayed(run, calls, "slots")  # pylint: disable=protected-access

    def pairs(self):
        """``(pairs, open)``: ascending distinct uint64 pair keys and the open PCs."""
        keys = np.unique(np.concatenate(self.keys)) if self.keys else np.zeros(0, np.uint64)
        return keys.astype(np.uint64).tobytes(), sorted(self.open)


# pylint: disable-next=too-many-arguments
def slots_separately(image, pc, calls, stored, *, max_cycles=MAX_CYCLES, ran=None):
    """``facts.slots`` with the pairs from :class:`Pairs`, their own replay."""
    pairs = Pairs(image, pc, calls, max_cycles)
    return F.slots(image, pc, calls, stored, max_cycles=max_cycles, ran=ran, pairs=pairs)
