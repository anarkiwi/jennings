"""Time each route of :func:`jennings.memo.flow` on its own, per tune of the flow gate.

``run HVSC INDEX OUT`` times, after the memo's first ``QUICK`` calls, the fed route, the memo
over the limit from call 0 and the far routes on the fed route's learning, in contained
processes (``--only``, ``--n`` and ``--seed`` as ``flow_survey``); ``tally OUT`` sums orders.
"""

import argparse
import collections
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import flow_survey  # noqa: E402  pylint: disable=wrong-import-position

#: The routes timed after the first memo, in the order ``flow`` takes them on main.
ROUTES = ("fed", "memo", "far")
#: The orders ``tally`` sums: far needs the fed route's learning, so it follows fed.
ORDERS = (ROUTES, ("fed", "far", "memo"), ("memo", "fed", "far"))


def _ints(stats):
    return {k: int(v) for k, v in stats.items() if isinstance(v, int)}


def routes(mpu, play, limit, send):
    """Send a record per route of ``flow`` on ``mpu``: ``first`` (the memo to ``QUICK``), then,
    where it is open, ``fed``, ``memo`` (over ``limit`` from call 0) and ``far``."""
    # pylint: disable=import-outside-toplevel
    from jennings import memo
    from jennings.coverage import components as C

    ram = flow_survey.RAM
    state = {"cells": memo.state_cells(**ram), "volatile": ram["volatile"]}
    kw = (play, 0, flow_survey.MAX_CYCLES)
    t = time.perf_counter()
    first = memo.orbit(C.machine(mpu), *kw, min(limit, memo.QUICK), **state)
    send({"route": "first", "end": first[0], "seconds": time.perf_counter() - t, **_ints(first[4])})
    if first[0] != "open" or limit <= memo.QUICK:
        return
    volatile = list(ram["volatile"])
    learned, cache = min(limit, max(memo.QUICK, memo.FIRST)), {}
    t = time.perf_counter()
    fed = memo._fed(C.machine(mpu), *kw, learned, volatile, cache)
    send(
        {
            "route": "fed",
            "closed": fed is not None,
            "by": None if fed is None else fed[2]["route"],
            "seconds": time.perf_counter() - t,
        }
    )
    t = time.perf_counter()
    got = memo.orbit(C.machine(mpu), *kw, limit, **state)
    send(
        {
            "route": "memo",
            "closed": got[0] == "closed",
            "end": got[0],
            "calls": int(got[1]),
            "seconds": time.perf_counter() - t,
        }
    )
    t = time.perf_counter()
    far = memo._far(C.machine(mpu), *kw, limit, learned, volatile, cache)
    send(
        {
            "route": "far",
            "closed": far is not None,
            "by": None if far is None else far[2]["route"],
            "seconds": time.perf_counter() - t,
        }
    )


def run(conn, job):
    """A contained run of ``job`` (path, limit, GiB, states spec), its records sent on ``conn``."""
    path, limit, memory, spec = job
    from jennings.coverage import components  # pylint: disable=import-outside-toplevel

    play, states = flow_survey.prelude(path, memory, spec)
    got = []

    def send(rec):
        got.append({k: round(v, 3) if isinstance(v, float) else v for k, v in rec.items()})
        conn.send({"stage": "routes", "routes": list(got)})

    routes(components.machine(states[0]), play, limit, send)
    conn.send({"stage": "done", "routes": got})


def timed(path, opts, ctx):
    """The record of one tune: its routes timed in a contained run."""
    job = (str(path), opts.limit, opts.memory, opts.states)
    return {"path": str(path), **flow_survey.contained(job, opts.wall, ctx, run)}


def costs(rec, order):
    """``(seconds, closing route)`` of ``rec``'s routes taken in ``order`` until one closes,
    after the first memo; None where a route it needs was not timed."""
    by = {r["route"]: r for r in rec.get("routes", ())}
    if "first" not in by:
        return None
    total = by["first"]["seconds"]
    if by["first"]["end"] != "open":
        return total, "first"
    for name in order:
        if name not in by:
            return None
        total += by[name]["seconds"]
        if by[name]["closed"]:
            return total, name
    return total, None


def tally(rows, orders=ORDERS):
    """Lines of text: per order of :data:`ROUTES`, the seconds and closing routes over ``rows``."""
    out = [f"{len(rows)} tunes, {sum(r.get('stage') == 'done' for r in rows)} timed whole"]
    for order in orders:
        done = [g for g in (costs(r, order) for r in rows) if g is not None]
        ends = collections.Counter(str(g[1]) for g in done)
        seconds = sum(g[0] for g in done)
        out.append(f"{'-'.join(order)}: {len(done)} tunes, {seconds:.1f} s, closing {dict(ends)}")
    return out


def main(argv=None):
    """Command line entry."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    flow_survey.sample_args(sub.add_parser("run", parents=[flow_survey.limits_parser(900)]))
    t = sub.add_parser("tally")
    t.add_argument("out", type=pathlib.Path)
    opts = p.parse_args(argv)
    if opts.command == "run":
        flow_survey.survey(opts, timed)
    else:
        print("\n".join(tally(flow_survey.load(opts.out))))


if __name__ == "__main__":
    main()
