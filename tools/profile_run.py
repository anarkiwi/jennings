"""Run one saved workload of jennings for a profiler.

``certify``: a captured :func:`facts.certify` call; ``cert``: :func:`certificate.certify` of its
first state; ``flow``: :func:`memo.flow` of a ``play``/``states`` pickle's first state, as the
HVSC gate runs it. ``--cprofile OUT`` writes stats, ``--wall S`` stops after ``S`` seconds.
"""

import argparse
import cProfile
import json
import pickle
import signal
import sys
import time

FLOW_RAM = {"keep": [range(0xD000), range(0xE000, 0x10000)], "volatile": [range(0xD000, 0xE000)]}
FLOW_CYCLES = 2_000_000


def certify_job(doc):
    """The captured :func:`facts.certify` call of ``doc``."""
    from jennings.coverage import facts  # pylint: disable=import-outside-toplevel

    return lambda: facts.certify(
        doc["states"], doc["pc"], doc["volatile"], doc["values"], **doc["kwargs"]
    )


def cert_job(doc):
    """:func:`certificate.certify` of ``doc``'s first state as :func:`facts.certificate` runs it."""
    # pylint: disable=import-outside-toplevel
    from jennings.coverage import certificate, facts

    kw = doc["kwargs"]
    state = facts._flat(doc["states"][0])  # pylint: disable=protected-access
    return lambda: certificate.certify(
        state,
        doc["pc"],
        kw.get("limit", facts.LIMIT),
        max_cycles=kw.get("max_cycles", facts.MAX_CYCLES),
        exclude=facts.exclude(doc["volatile"]),
        inputs=kw.get("inputs", facts.IO),
    )


def flow_job(doc):
    """:func:`memo.flow` of ``doc``'s first state, as the HVSC gate runs it."""
    # pylint: disable=import-outside-toplevel
    from jennings import memo
    from jennings.coverage import components

    mpu = components.machine(doc["states"][0])
    limit = doc.get("limit", 4_000_000)
    return lambda: memo.flow(mpu, doc["play"], 0, FLOW_CYCLES, limit, **FLOW_RAM)


JOBS = {"certify": certify_job, "cert": cert_job, "flow": flow_job}


def summary(kind, got):
    """A small JSON-ready digest of a job's result."""
    if kind == "flow":
        return {"end": got[0], "states": got[1], "route": got[4].get("route")}
    if kind == "cert":
        return {"type": type(got).__name__, "calls": getattr(got, "calls", None)}
    return {"states": len(got.states), "accesses": len(got.accesses), "edges": len(got.edges)}


def main(argv=None):
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=sorted(JOBS))
    ap.add_argument("pickle")
    ap.add_argument("--cprofile")
    ap.add_argument("--wall", type=int, default=0)
    opts = ap.parse_args(argv)
    with open(opts.pickle, "rb") as f:
        job = JOBS[opts.kind](pickle.load(f))
    prof = cProfile.Profile() if opts.cprofile else None
    start = time.time()

    def stop(*_):
        if prof is not None:
            prof.disable()
            prof.dump_stats(opts.cprofile)
        print(json.dumps({"kind": opts.kind, "seconds": time.time() - start, "capped": True}))
        sys.stdout.flush()
        sys.exit(124)

    if opts.wall:
        signal.signal(signal.SIGALRM, stop)
        signal.alarm(opts.wall)
    if prof is not None:
        prof.enable()
    got = job()
    if prof is not None:
        prof.disable()
        prof.dump_stats(opts.cprofile)
    out = {"kind": opts.kind, "seconds": time.time() - start, **summary(opts.kind, got)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
