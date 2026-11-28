"""Reads of inputs, each made again with every other byte (``docs/coverage.md``).

An input is an address whose value the program does not determine (the SID's voice 3
readback): :func:`check` runs calls with every data load of one made again with each other
byte, and :func:`dependent` names each read shown to reach more than volatile stores.
"""

import functools
import operator
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from jennings.coverage import components as C
from jennings.devices.mpu6502 import MAX_FORKS, Inputs

__all__ = [
    "VOICE3",
    "Dependent",
    "Reads",
    "check",
    "dependent",
    "verified",
    "addresses",
    "split",
    "load_keys",
    "loads_of",
    "tainted",
    "returned",
]

#: The SID's voice 3 readback ``$D41B``-``$D41C`` and its mirrors to ``$D7FF``, as ranges.
VOICE3 = tuple((a, a + 2) for a in range(0xD41B, 0xD800, 0x20))


@dataclass(frozen=True)
class Dependent:
    """A read of an input not shown to reach only bytes stored to volatile addresses.

    Attributes:
        pc, address: the instruction that reads and the input it reads.
        change: what was otherwise with another byte read: ``"edge"``, ``"access"``,
            ``"ends"``, ``"read"`` (an input read otherwise than by one load), ``"state"``,
            ``"reached"`` (a volatile address loaded) or ``"made again"`` (in a segment
            whose runs are made again with other free values).
        at: the instruction it showed at; location: the location held otherwise.
        call, value: the call it showed in and the byte read; detail: it in words.
    """

    pc: int
    address: int
    change: str
    at: int = 0
    location: int = 0
    call: int = 0
    value: int = 0
    detail: str = ""


@dataclass(frozen=True)
class Reads:
    """What :func:`check` found of the reads of inputs over the calls.

    Attributes:
        sites: ``(pc, address)`` of every read, ascending.
        segments: ``(pc, address, segment)`` of those in cut calls, ascending.
        dependent: a :class:`Dependent` per site whose runs made again showed a change.
        reached: ``(pc, address, volatile)``: a volatile address a read's value was left in.
        forks: the runs made again; windows, alike: the reads' windows, and those alike an
            earlier one and not made again; exhausted: whether the runs reached their bound.
    """

    sites: tuple
    segments: tuple
    dependent: tuple
    reached: tuple
    forks: int
    windows: int
    alike: int
    exhausted: bool


def addresses(spans):
    """The addresses of ``spans`` (``(lo, hi)`` pairs or ranges), ascending."""
    return sorted({a for lo, hi in C.spans(spans) for a in range(lo, min(hi, 0x10000))})


def split(accesses, inputs):
    """``(accesses, reads)``: ``{(pc, kind): addresses}`` without the loads of the ranges
    ``inputs``, and those loads as ascending ``(pc, address)``."""
    if not inputs:
        return accesses, ()
    out, reads = {}, []
    for (pc, kind), at in accesses.items():
        at = np.asarray(at, np.int64)
        hit = C.excluded(at, inputs) & (kind == C.LOAD)
        reads += [(pc, a) for a in at[hit].tolist()]
        if not hit.all():
            out[(pc, kind)] = tuple(at[~hit].tolist())
    return out, tuple(sorted(reads))


_WORDS = {
    "edge": "control goes from $%(at)04X to $%(to)04X, not $%(was)04X",
    "access": "the instruction at $%(at)04X makes other accesses",
    "ends": "the call ends otherwise at $%(at)04X",
    "read": "the instruction at $%(at)04X reads an input otherwise than by one load",
    "state": "%(loc)s holds otherwise",
}


def _dependent(row, offset):
    """The :class:`Dependent` of a core ``depends`` row of a part from call ``offset``."""
    pc, address, call, value, change, at, to, was, loc = row
    how = _WORDS[change] % {"at": at, "to": to, "was": was, "loc": C.location(loc)}
    detail = "the read at $%04X of $%04X as $%02X: %s" % (pc, address, value, how)
    return Dependent(pc, address, change, at, loc, offset + call, value, detail)


# pylint: disable-next=too-many-arguments
def check(
    state,
    pc,
    calls,
    inputs,
    *,
    volatile=(),
    cuts=(),
    lead=0,
    acc=0,
    max_cycles=C.MAX_CYCLES,
    remap=None,
    live=0,
):
    """The :class:`Reads` of ``calls`` calls of ``pc`` from ``state``, every data load of an
    address of the ``(lo, hi)`` ranges ``inputs`` made again with each other byte; calls after
    the first ``lead`` cut at ``cuts``, ``volatile`` the ranges that hold no state.

    The calls run in parts, one per CPU; ``live`` adds registers some run reads unwritten."""
    ins, vol = addresses(inputs), addresses(volatile)
    jobs = max(1, min(len(os.sched_getaffinity(0)), calls // C.CHUNK))
    bounds = [calls * k // jobs for k in range(jobs + 1)]
    starts = C.starts(state, pc, bounds, acc, max_cycles, remap)
    with tqdm(total=calls, desc="inputs", unit="call", disable=calls <= C.CHUNK) as progress:
        lock = threading.Lock()

        def update(n):
            with lock:
                progress.update(n)

        def part(k):
            got = Inputs(ins, vol, sorted(cuts), max(0, lead - bounds[k]), MAX_FORKS // jobs, True)
            m, n = starts[k], bounds[k + 1] - bounds[k]
            C.drive(
                lambda c: m._core.check_inputs(got, pc, acc, max_cycles, c, remap), n, "", update
            )
            return got.checked()

        with ThreadPoolExecutor(jobs) as pool:
            parts = list(pool.map(part, range(jobs)))
    return _joined(parts, bounds, live)


def returned(parts, live=0):
    """Core ``depends`` rows, each with its part's index, of the registers ``pending`` in the
    core results ``parts`` that some run reads before writing (``live`` and each part's)."""
    live = functools.reduce(operator.or_, (got.get("live", 0) for got in parts), live)
    rows = []
    for k, got in enumerate(parts):
        for pc, address, call, value, regs in got.get("pending", ()):
            if regs & live:
                r = (regs & live & -(regs & live)).bit_length() - 1
                rows.append((k, (pc, address, call, value, "state", 0, 0, 0, C.REG + r)))
    return rows


def _joined(parts, bounds, live=0):
    """The :class:`Reads` of the core results ``parts`` of the calls from each of ``bounds``."""
    first = {}
    rows = [(k, row) for k, got in enumerate(parts) for row in got["depends"]]
    for k, row in rows + returned(parts, live):
        d = _dependent(row, bounds[k])
        if (d.pc, d.address) not in first or d.call < first[(d.pc, d.address)].call:
            first[(d.pc, d.address)] = d
    joined = {k: sorted({tuple(x) for got in parts for x in got[k]}) for k in ("reads", "segments")}
    return Reads(
        sites=tuple(joined["reads"]),
        segments=tuple(joined["segments"]),
        dependent=tuple(first[k] for k in sorted(first)),
        reached=tuple(sorted({tuple(x) for got in parts for x in got["reached"]})),
        forks=sum(got["forks"] for got in parts),
        windows=sum(got["windows"] for got in parts),
        alike=sum(got["alike"] for got in parts),
        exhausted=any(got["exhausted"] for got in parts),
    )


def dependent(reads, accesses, again=()):
    """The :class:`Dependent` reads of ``reads``: those its runs made again showed, those whose
    value was left in a volatile address some load of ``accesses`` (access keys) reads, and
    those in a segment of ``again``, the segments whose runs are made again."""
    loads = np.asarray(accesses, np.int64)
    loads = loads[loads >> 16 & 1 == 0]
    out = {(d.pc, d.address): d for d in reads.dependent}
    for pc, address, volatile in reads.reached:
        at = loads[loads & 0xFFFF == volatile] >> 17
        if at.size and (pc, address) not in out:
            how = "the read at $%04X of $%04X is left in $%04X, which $%04X loads"
            how %= (pc, address, volatile, int(at[0]))
            out[(pc, address)] = Dependent(pc, address, "reached", int(at[0]), volatile, detail=how)
    for pc, address, seg in reads.segments:
        if seg in again and (pc, address) not in out:
            how = "the read at $%04X of $%04X is in segment %d, whose runs are made again"
            out[(pc, address)] = Dependent(
                pc, address, "made again", detail=how % (pc, address, seg)
            )
    return tuple(out[k] for k in sorted(out))


def verified(state, cert, run, how, live=0):
    """``(failure, seen)``: :func:`check` of the calls of the certificate ``cert`` as Verdict
    fields, ``failure`` ``(condition, detail)`` or None; ``run`` is ``(remap, access keys of
    the replay)``, ``how`` ``(volatile, cuts, lead, segments made again)``, ``live`` as check's."""
    (remap, acc), (volatile, cuts, lead, again) = run, how
    kw = {"acc": cert.acc, "max_cycles": cert.max_cycles, "remap": remap}
    if live:
        kw["live"] = live
    got = check(
        state, cert.pc, cert.calls, cert.inputs, volatile=volatile, cuts=cuts, lead=lead, **kw
    )
    found = dependent(got, acc, again)
    seen = {"reads": got.sites, "dependent": found, "reached": got.reached, "forks": got.forks}
    if got.exhausted:
        return ("replay", "more than %d runs made again" % MAX_FORKS), seen
    if found:
        return ("inputs", found[0].detail), seen
    return None, seen


def load_keys(reads):
    """Ascending access keys of the loads ``(pc, address)`` ``reads``."""
    return np.unique(np.asarray([np.int64(pc) << 17 | a for pc, a in reads], np.int64))


def loads_of(acc, spans):
    """The addresses of ``spans`` the data loads of access keys ``acc`` take, ascending."""
    loads = acc[acc >> 16 & 1 == 0] & 0xFFFF
    return np.unique(loads[C.excluded(loads, spans)])


def tainted(got, spans):
    """Whether a location of ``spans`` taints a site or an end-of-call value of a learner's
    result ``got``."""
    s = np.frombuffer(got["sites"], np.uint64).astype(np.int64) & ((1 << C.SITE_BITS) - 1)
    d = np.frombuffer(got["deps"], np.uint64).astype(np.int64) & 0xFFFFFFFF
    return bool(C.excluded(np.union1d(s, d), spans).any())
