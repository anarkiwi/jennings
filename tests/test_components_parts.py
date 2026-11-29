"""The parts of jennings.coverage.components that need no native core."""

import numpy as np

from jennings.coverage import components as C
from jennings.devices.mpu6502 import CONST, REG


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


def test_closures_are_sink_components_with_their_ancestors_smallest_first():
    deps = {2: {1}, 3: {2, 4}, 4: {3}, 6: {5}, 7: {7}}
    cond, sets, g = C.condensed(deps, range(1, 8))
    assert len(cond) == 6 and g.number_of_edges() == 5
    assert max(sets.values(), key=len) == {1, 2, 3, 4}
    cls, _ = C.closures(deps, range(1, 8))
    assert cls == (frozenset({7}), frozenset({5, 6}), frozenset({1, 2, 3, 4}))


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
