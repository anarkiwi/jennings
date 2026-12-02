"""The parts of jennings.coverage.components that need no native core."""

import random
import types

import networkx as nx
import numpy as np
import pytest

from jennings.coverage import components as C
from jennings.coverage import counters
from jennings.devices.mpu6502 import CONST, REG, Digraph
from jennings.memory import NATIVE

#: Tests whose graphs are condensed by the native core.
needs_native = pytest.mark.skipif(not NATIVE, reason="native core not built")


def learner_result(persistent, deps, edges, sites):
    """A Learner result's bytes: ``deps`` ``{loc: srcs}``, ``sites`` ``{(pc, kind): locs}``."""
    pairs = [loc << 32 | src for loc, srcs in deps.items() for src in srcs]
    keys = [
        (pc << 2 | C._KINDS.index(kind)) << C.SITE_BITS | loc
        for (pc, kind), locs in sites.items()
        for loc in locs
    ]
    as_bytes = lambda v, t: np.asarray(v, t).tobytes()
    return {
        "persistent": as_bytes(persistent, np.uint32),
        "deps": as_bytes(pairs, np.uint64),
        "edges": as_bytes([a << 16 | b for a, b in edges], np.uint64),
        "sites": as_bytes(keys, np.uint64),
    }


def test_locations_are_named_as_addresses_registers_and_constants():
    assert C.location(0x00FB) == "$00FB" and C.location(CONST + 0x1003) == "#$1003"
    assert C.location(REG + 99) == "r99" and C.location(REG + 1) == C.REGISTERS[1]


def test_spans_sort_ranges_and_pairs_and_split_stepped_ranges():
    got = C.spans([range(0xD000, 0xE000), (0x10, 0x20), range(4, 9, 2)])
    assert got == ((4, 5), (6, 7), (8, 9), (0x10, 0x20), (0xD000, 0xE000))
    locs = [3, 4, 0x1F, 0x20, 0xD400, REG + 4]
    assert C.excluded(locs, got).tolist() == [False, True, True, False, True, False]


@needs_native
def test_closures_are_sink_components_with_their_ancestors_smallest_first():
    deps = {2: {1}, 3: {2, 4}, 4: {3}, 6: {5}, 7: {7}}
    g = C.Graph(deps, range(1, 8))
    assert len(g) == 6 and len(g.edges) == 5
    assert max(g.closed(range(len(g))), key=len) == {1, 2, 3, 4}
    cls, _ = C.closures(deps, range(1, 8))
    assert cls == (frozenset({7}), frozenset({5, 6}), frozenset({1, 2, 3, 4}))


def nx_reference(deps, cells):
    """networkx's condensation of ``deps`` over ``cells``, as the graph core replaced it."""
    g = nx.DiGraph()
    g.add_nodes_from(cells)
    g.add_edges_from((s, c) for c in cells for s in deps.get(c, ()) if s in cells and s != c)
    return g, nx.condensation(g)


def random_deps(rng):
    """A random dependence map over up to 40 cells, some sources outside them."""
    cells = rng.sample(range(0, 300, 3), rng.randrange(1, 40))
    deps = {c: set(rng.sample(range(0, 303, 3), rng.randrange(0, 5))) for c in cells}
    return deps, cells


@needs_native
@pytest.mark.parametrize("seed", range(60))
def test_the_graph_core_condenses_as_networkx_does(seed):
    rng = random.Random(seed)
    deps, cells = random_deps(rng)
    ref, cond = nx_reference(deps, set(cells))
    g = C.Graph(deps, reversed(cells))
    assert set(g.edges) == set(ref.edges)
    members = {n: frozenset(cond.nodes[n]["members"]) for n in cond}
    assert sorted(map(frozenset, g.members), key=C.closure_order) == sorted(
        members.values(), key=C.closure_order
    )
    of = {frozenset(m): n for n, m in enumerate(g.members)}
    for n, m in members.items():
        mine = of[m]
        up = {of[members[p]] for p in cond.predecessors(n)}
        assert set(g.predecessors(mine)) == up
        ancestors = m.union(*(members[a] for a in nx.ancestors(cond, n)))
        assert g.closed([mine]) == [ancestors]
    assert {of[members[n]] for n in cond if cond.out_degree(n) == 0} == set(g.sinks())
    assert g.depth() == nx.dag_longest_path_length(cond)
    seeds = rng.sample(cells, rng.randrange(0, len(cells) + 1))
    want = set(seeds).union(*(nx.ancestors(ref, c) for c in seeds))
    assert g.ancestors(seeds) == want
    nx_closures = sorted(
        (
            members[n].union(*(members[a] for a in nx.ancestors(cond, n)))
            for n in cond
            if cond.out_degree(n) == 0
        ),
        key=C.closure_order,
    )
    assert list(C.closures(deps, cells)[0]) == nx_closures


@needs_native
def test_the_native_graph_refuses_edges_and_components_it_does_not_hold():
    with pytest.raises(ValueError, match="length"):
        Digraph(3, [0, 1], [1])
    with pytest.raises(ValueError, match="range"):
        Digraph(2, [0], [2])
    g = Digraph(2, [0], [1])
    with pytest.raises(ValueError, match="component"):
        g.predecessors(2)
    with pytest.raises(ValueError, match="component"):
        g.closed([[5]])
    assert len(Digraph(0, [], [])) == 0 and Digraph(0, [], []).longest() == 0


@needs_native
def test_learner_results_become_components_feeding_from_the_sites_they_taint():
    got = learner_result(
        persistent=[1, 2, 3, 0x0150, 0xD012],
        deps={2: {1, 2}, 3: {3}, 0x0150: {2}},
        edges=[(0x1000, 0x1002), (0x1002, 0x1005)],
        sites={(0x1002, "r"): {2}, (0x1005, "b"): {0xD012}, (0x1007, "v"): {3}},
    )
    comps = C._components(got, 10, (C.STACK, C.IO))
    assert comps.persistent == (1, 2, 3) and comps.calls == 10
    assert comps.deps == {2: frozenset({1}), 0x0150: frozenset({2})}
    assert comps.edges == {(0x1000, 0x1002), (0x1002, 0x1005)}
    assert comps.sites[(0x1005, "b")] == {0xD012} and comps.sites[(0x1007, "v")] == {3}
    assert comps.closures == (frozenset({3}), frozenset({1, 2})) and comps.feed == {1, 2}
    assert comps.feeding == (1,)


@needs_native
def test_widening_joins_the_cells_that_told_a_conflict_apart_with_their_ancestors():
    got = learner_result([1, 2, 3, 4], {2: {1}, 4: {3}}, [], {(0x10, "w"): {2}})
    comps = C._components(got, 4, ())
    assert comps.closures == (frozenset({1, 2}), frozenset({3, 4})) and comps.feed == {1, 2}
    cyc = C.Cycles(
        closures={},
        feed=(0, 1),
        conflicts={0: (0, 1, frozenset({4})), "feed": (0, 1, frozenset({3}))},
        calls=4,
    )
    wide = C.widen(comps, cyc)
    assert wide.closures == (frozenset({1, 2, 3, 4}),) and wide.feed == {1, 2, 3}
    assert wide.feeding == (0,)


#: Three closures tied on size and smallest cell, each a sink with the ancestor 0.
TIED = {13: {0}, 35: {0}, 36: {0}}


def tied_comps(order):
    """Components over :data:`TIED`, the learner's arrays in the given cell `order`."""
    deps = {c: TIED[c] for c in order if c in TIED}
    return C._components(learner_result(order, deps, [], {(0x10, "r"): {13}}), 4, ())


@needs_native
def test_closures_tied_on_size_and_smallest_cell_are_ordered_by_their_members():
    want = (frozenset({0, 13}), frozenset({0, 35}), frozenset({0, 36}))
    for order in ([0, 13, 35, 36], [36, 35, 13, 0], [35, 0, 36, 13]):
        deps = {c: TIED[c] for c in reversed(order) if c in TIED}
        assert C.closures(deps, order)[0] == want
        assert tied_comps(order).closures == want
    assert sorted(want, key=C.closure_order) == list(want)
    assert C.closure_order({3, 1}) < C.closure_order({0, 1, 2})


@needs_native
def test_widening_that_adds_nothing_returns_its_input():
    comps = tied_comps([0, 13, 35, 36])
    nothing = {i: (0, 1, frozenset()) for i in range(len(comps.closures))}
    assert C.widen(comps, C.Cycles({}, (0, 1), nothing, 4)) == comps


@needs_native
def test_conflicts_no_cell_explains_end_the_widening(monkeypatch):
    comps, rounds = tied_comps([0, 13, 35, 36]), []

    def measure(_rows, comps, _known=None):
        rounds.append(comps.closures)
        assert len(rounds) < 50, "the widening does not end"
        conflicts = {i: (0, 1, frozenset()) for i in range(len(comps.closures))}
        return C.Cycles({}, (0, 1), conflicts, 4)

    monkeypatch.setattr(C, "_measure", measure)
    with pytest.raises(RuntimeError, match="no persistent cell explains"):
        C._autonomous(np.zeros((5, 4), np.uint8), comps)
    assert len(rounds) == 1


def test_calls_are_driven_in_chunks_and_a_call_not_ending_at_its_rts_raises():
    asked, done = [], []
    C.drive(lambda n: asked.append(n) or "sp", 2 * C.CHUNK + 5, "t", done.append)
    assert asked == done == [C.CHUNK, C.CHUNK, 5]
    C.drive(lambda n: asked.append(n) or "sp", 3, "t")
    assert asked[-1] == 3
    stops = iter(["sp", "brk"])
    with pytest.raises(RuntimeError, match="after 4096"):
        C.drive(lambda n: next(stops), 3 * C.CHUNK, "t", done.append)


def test_progressions_are_found_only_where_every_gap_is_equal():
    assert counters.progression([4, 7, 10]) == (4, 3, 3)
    assert counters.progression([9]) == (9, 0, 1)
    assert counters.progression([]) is None and counters.progression([1, 2, 4]) is None


def ram_at(code, at=0x1000):
    """64 KiB with ``code`` at ``at``."""
    ram = bytearray(0x10000)
    ram[at : at + len(code)] = code
    return ram


def test_the_constant_a_store_adds_to_its_cell_is_read_from_the_code():
    added = lambda code, site, cell=0x10: counters._added(ram_at(code), 0x1000 + site, cell)
    assert added([0xE6, 0x10], 0) == 1 and added([0xCE, 0x34, 0x12], 0, 0x1234) == -1
    assert added([0xE6, 0x11], 0) is None and added([0xEA, 0x10], 0) is None
    assert added([0xA5, 0x10, 0x18, 0x69, 0x03, 0x85, 0x10], 5) == 3
    assert added([0x38, 0xA5, 0x10, 0xE9, 0x02, 0x85, 0x10], 5) == -2
    assert added([0x18, 0xAD, 0x10, 0x00, 0x69, 0x01, 0x8D, 0x10, 0x00], 6) == 1
    assert added([0xA5, 0x10, 0xEA, 0x69, 0x03, 0x85, 0x10], 5) is None
    assert added([0xA5, 0x10, 0x18, 0xEA, 0x03, 0x85, 0x10], 5) is None
    assert added([0xA4, 0x10, 0x18, 0x69, 0x03, 0x85, 0x10], 5) is None


def test_a_counter_is_described_by_its_sites_period_and_indexed_progressions():
    cell, pc = 0x10, 0x1000
    flows = types.SimpleNamespace(
        sites={(pc, C.VALUE): {cell}, (0x1010, C.LOAD): {cell}, (0x1020, C.CONTROL): {7}},
        deps={cell: {cell}},
    )
    loads = np.array([0x1010 << 17 | a for a in (0x2000, 0x2002, 0x2004)], np.int64)
    trace = types.SimpleNamespace(arrivals={pc: 3}, accesses=loads)
    got = counters._counter(cell, {pc: 0xFE}, flows, trace)
    assert got.use == counters.INDEX and got.sites == ((0x1010, C.LOAD),)
    assert got.period == 128 and got.indexed == ((0x1010, 0x2000, 2, 3),)
    assert got.steps == ((pc, -2),)
    quiet = types.SimpleNamespace(sites={(pc, C.VALUE): {cell}}, deps={0x11: {cell}})
    got = counters._counter(
        cell, {pc: 1}, quiet, types.SimpleNamespace(arrivals={}, accesses=loads)
    )
    assert got.use == counters.READ and got.period is None and got.indexed == ()
