"""Wall seconds and calls of jennings' stage functions over one ``tools/profile_run.py`` job.

Each function of :data:`STAGES` is wrapped with a timer (inclusive, outermost call only, so
recursion is not counted twice); the table goes to ``--out`` as JSON and to stdout.
"""

import argparse
import collections
import importlib
import json
import pickle
import signal
import sys
import time

import profile_run

STAGES = (
    "jennings.coverage.facts:certificate",
    "jennings.coverage.facts:closure",
    "jennings.coverage.facts:flowed",
    "jennings.coverage.facts:_flow_values",
    "jennings.coverage.facts:stored_first",
    "jennings.coverage.facts:_closed_values",
    "jennings.coverage.facts:_valued",
    "jennings.coverage.facts:classes",
    "jennings.coverage.facts:valued",
    "jennings.coverage.facts:_cells",
    "jennings.coverage.facts:cell_values",
    "jennings.coverage.facts:scratch",
    "jennings.coverage.facts:slot_values",
    "jennings.coverage.facts:fetches",
    "jennings.coverage.facts:slots",
    "jennings.coverage.certificate:certify",
    "jennings.coverage.certificate:verify",
    "jennings.coverage.certificate:_taint_calls",
    "jennings.coverage.certificate:_replay",
    "jennings.coverage.certificate:closure",
    "jennings.coverage.certificate:by_segments",
    "jennings.coverage.certificate:by_driven",
    "jennings.coverage.components:learn",
    "jennings.coverage.components:cover",
    "jennings.coverage.components:cover_calls",
    "jennings.coverage.components:_autonomous",
    "jennings.coverage.components:widen",
    "jennings.coverage.components:closures",
    "jennings.coverage.components:_with_ancestors",
    "jennings.coverage.components:_learn_on",
    "jennings.coverage.components:_components",
    "jennings.coverage.components:trajectory",
    "jennings.coverage.components:starts",
    "jennings.coverage.components:Calls.run",
    "jennings.coverage.components:Calls.repeat",
    "jennings.coverage.segments:propose",
    "jennings.coverage.segments:examine",
    "jennings.coverage.segments:cut",
    "jennings.memo:orbit",
    "jennings.memo:_fed",
    "jennings.memo:_far",
    "jennings.memo:_events",
    "jennings.kept:kept_orbit",
    "jennings.kept:native",
)


def wrap(stat, spec):
    """Wrap the function ``module:name`` (or ``module:Class.name``) with a timer in ``stat``."""
    mod, _, path = spec.partition(":")
    owner = importlib.import_module(mod)
    *outer, name = path.split(".")
    for o in outer:
        owner = getattr(owner, o)
    f = getattr(owner, name, None)
    if f is None:
        return
    depth = [0]

    def timed(*a, **k):
        s = stat[spec]
        s[0] += 1
        depth[0] += 1
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            depth[0] -= 1
            if depth[0] == 0:
                s[1] += time.perf_counter() - t

    setattr(owner, name, timed)


def main(argv=None):
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=sorted(profile_run.JOBS))
    ap.add_argument("pickle")
    ap.add_argument("--out")
    ap.add_argument("--wall", type=int, default=0)
    opts = ap.parse_args(argv)
    stat = collections.defaultdict(lambda: [0, 0.0])
    for spec in STAGES:
        wrap(stat, spec)
    with open(opts.pickle, "rb") as f:
        job = profile_run.JOBS[opts.kind](pickle.load(f))
    start = time.time()

    def report(capped):
        out = {"seconds": time.time() - start, "capped": capped, "stages": dict(stat)}
        if opts.out:
            with open(opts.out, "w", encoding="utf-8") as f:
                json.dump(out, f)
        print(f"total {out['seconds']:.1f} s{' (capped)' if capped else ''}")
        for k, (n, s) in sorted(stat.items(), key=lambda kv: -kv[1][1]):
            print(f"{s:9.2f} s {100 * s / max(out['seconds'], 1e-9):5.1f}% {n:7d}  {k}")
        sys.stdout.flush()

    def stop(*_):
        report(True)
        sys.exit(124)

    if opts.wall:
        signal.signal(signal.SIGALRM, stop)
        signal.alarm(opts.wall)
    try:
        job()
    except Exception as e:  # pylint: disable=broad-exception-caught
        print(f"raised {type(e).__name__}: {e}")
    report(False)


if __name__ == "__main__":
    main()
