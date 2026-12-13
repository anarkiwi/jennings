"""The data-only taints :func:`jennings.coverage.certificate.verify` checks a certificate by:
every certified call, or each class's first call of a census of them, checked against the
replay (docs/coverage.md).
"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from tqdm import tqdm

from jennings import memo
from jennings.coverage import components as C
from jennings.devices.mpu6502 import Census, Learner

#: The element type of each array of a learner's result that is a union over its calls.
LEARNED = {
    "sites": np.uint64,
    "deps": np.uint64,
    "edges": np.uint64,
    "written": np.uint16,
    "registers_read": np.uint32,
    "registers_written": np.uint32,
}


def _or_by_key(keys, rows):
    """``(keys, rows)``: the distinct ``keys`` ascending, each with the OR of its ``rows``."""
    if not keys.size:
        return keys, rows
    order = np.argsort(keys, kind="stable")
    keys, rows = keys[order], rows[order]
    start = np.flatnonzero(np.diff(keys.astype(np.int64), prepend=-1))
    return keys[start], np.bitwise_or.reduceat(rows, start)


class Learned:  # pylint: disable=too-few-public-methods
    """The union of learners' results, as one learner's over all their calls.

    Each array of :data:`LEARNED` is the union of the learners'. ``persistent`` is not a union
    of theirs, being the registers some call reads before writing that some call, maybe
    another learner's, writes; it holds only registers (the memory some call writes is
    ``written``)."""

    def __init__(self, parts):
        got = {
            k: np.unique(np.concatenate([np.frombuffer(p[k], t) for p in parts]))
            for k, t in LEARNED.items()
        }
        got["persistent"] = np.intersect1d(got["registers_read"], got["registers_written"])
        got["bit_sites"] = np.unique(
            np.concatenate([np.frombuffer(p.get("bit_sites", b""), np.uint64) for p in parts])
        )
        got["bit_deps"], got["bit_rows"] = _or_by_key(
            np.concatenate([np.frombuffer(p.get("bit_deps", b""), np.uint64) for p in parts]),
            np.concatenate([np.frombuffer(p.get("bit_rows", b""), np.uint64) for p in parts]),
        )
        self._got = {k: v.tobytes() for k, v in got.items()}

    def learned(self):
        """The arrays of :data:`LEARNED` and ``persistent``, each sorted."""
        return self._got


def taint_calls(state, cert, written, remap):
    """Data-only :class:`~jennings.devices.mpu6502.Learner` results over every certified call.

    The calls are cut into one run per processor, each tainted from the entry a plain replay
    reaches it at: a call's taint starts from its own entry, so the runs share nothing."""
    args = (cert.pc, cert.acc, cert.max_cycles)
    jobs = max(1, min(len(os.sched_getaffinity(0)), cert.calls // C.CHUNK))
    cuts = [cert.calls * k // jobs for k in range(jobs + 1)]
    starts = C.starts(state, cert.pc, cuts, cert.acc, cert.max_cycles, remap)

    with tqdm(
        total=cert.calls, desc="verify", unit="call", disable=cert.calls <= C.CHUNK, mininterval=1
    ) as progress:
        lock = threading.Lock()

        def update(n):
            with lock:
                progress.update(n)

        def taint(k):
            learner = Learner({}, written, bits=bool(getattr(cert, "masks", ())))
            m = starts[k]
            C.drive(lambda n: m.learn(learner, *args, n, remap), cuts[k + 1] - cuts[k], "", update)
            return learner.learned()

        with ThreadPoolExecutor(jobs) as pool:
            return Learned(list(pool.map(taint, range(jobs))))


def classes_of(state, cert, remap=None):
    """A :class:`~jennings.devices.mpu6502.Census` of ``cert``'s calls from ``state``."""
    cen, m = Census([]), C.machine(state)
    C.drive(
        lambda n: m.census(cen, cert.pc, cert.acc, cert.max_cycles, n, remap),
        cert.calls,
        "classes",
    )
    return cen


def agrees(cen, calls, acc, edges):
    """Whether the first ``calls`` calls of census ``cen`` made the data accesses and edges a
    replay of them made (``acc``, ``edges``: orbit keys)."""
    got = cen.firsts()
    keys = {}
    for name in ("accesses", "edges"):
        items, at = got[name]
        keys[name] = np.frombuffer(items, np.uint64)[np.frombuffer(at, np.uint32) < calls]
    mine = memo._orbit_keys(keys["accesses"], ())
    return np.array_equal(np.unique(mine.astype(np.int64)), np.unique(acc)) and np.array_equal(
        np.unique(keys["edges"].astype(np.int64)), np.unique(edges)
    )


def taint_classes(state, cert, written, remap, census=None, replayed=None):
    """As :func:`taint_calls`, over the first call of each class of ``census`` (of exactly
    the calls; a new one where None), each restored. None where the census' accesses and edges
    are not ``replayed``'s, or a restored first call, run again, is not of its own class."""
    cen = classes_of(state, cert, remap) if census is None else census
    if cen.calls != cert.calls or (replayed is not None and not agrees(cen, cert.calls, *replayed)):
        return None
    again, m = cen.prefix(cen.calls), C.machine(state)
    learner = Learner({}, written, bits=bool(getattr(cert, "masks", ())))
    args = (cert.pc, cert.acc, cert.max_cycles)
    for cls in tqdm(
        range(cen.classes), desc="verify", unit="class", disable=cen.classes <= C.CHUNK
    ):
        m.restore(cen, cls)
        m.learn(learner, *args, 1, remap)
        m.restore(cen, cls)
        m.census(again, *args, 1, remap)
        if again.class_of(again.calls - 1) != cls:
            return None
    return learner


TAINT = {"calls": taint_calls, "classes": taint_classes}
#: The taints :func:`verify` takes.
TAINTS = tuple(TAINT)
