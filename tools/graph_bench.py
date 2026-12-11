"""Time the graph steps of a state's learned components: the native core against networkx.

    python tools/graph_bench.py STATES.pkl [--calls N] [--repeat K]

``STATES.pkl`` pickles ``{"play", "states"}``; the first state's components are learned over
``N`` calls as ``memo.flow`` learns them, then closures and the feed set are found both ways.
"""

import argparse
import pickle
import time

import networkx as nx
from tqdm import tqdm

from jennings.coverage import components as C


def nx_condensed(deps, cells):
    """``(graph, condensation)`` of ``deps`` (``src -> loc``) over ``cells`` by networkx, as
    components condensed it before its native graph."""
    g = nx.DiGraph()
    g.add_nodes_from(cells)
    g.add_edges_from((s, c) for c in cells for s in deps.get(c, ()) if s in g and s != c)
    return g, nx.condensation(g)


def by_networkx(deps, cells, tainted):
    """``(closures, feed)`` by networkx's condensation and one search per tainted cell."""
    g, cond = nx_condensed(deps, cells)
    members = {n: frozenset(cond.nodes[n]["members"]) for n in cond}
    sinks = [n for n in cond if cond.out_degree(n) == 0]
    closed = [members[n].union(*(members[a] for a in nx.ancestors(cond, n))) for n in sinks]
    feed = set(tainted)
    for c in tainted:
        feed |= nx.ancestors(g, c)
    return tuple(sorted(closed, key=C.closure_order)), frozenset(feed)


def by_core(deps, cells, tainted):
    """``(closures, feed)`` by :class:`~jennings.coverage.components.Graph`."""
    closures, g = C.closures(deps, cells)
    return closures, g.ancestors(tainted)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("states")
    ap.add_argument("--calls", type=int, default=1 << 18)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument(
        "--exclude",
        type=lambda v: range(*(int(x, 16) for x in v.split(":"))),
        action="append",
        default=[],
        metavar="LO:HI",
        help="hex, a range excluded from state (repeatable)",
    )
    args = ap.parse_args(argv)
    with open(args.states, "rb") as f:
        doc = pickle.load(f)
    state = C.machine(doc["states"][0])
    comps = C.learn(state, doc["play"], args.calls, exclude=tuple(args.exclude))
    deps, cells, tainted = comps.deps, comps.persistent, C._tainted(comps)
    edges = sum(1 for c in cells for s in deps.get(c, ()) if s in set(cells) and s != c)
    print(f"persistent {len(cells)}, edges {edges}, tainted {len(tainted)}")
    got = {}
    for name, way in tqdm((("networkx", by_networkx), ("core", by_core)), desc="ways"):
        best = None
        for _ in range(args.repeat):
            t = time.perf_counter()
            got[name] = way(deps, cells, tainted)
            best = min(best or 1e9, time.perf_counter() - t)
        print(f"{name}: {best:.4f} s, {len(got[name][0])} closures, feed {len(got[name][1])}")
    print("equal:", got["networkx"] == got["core"])


if __name__ == "__main__":
    main()
