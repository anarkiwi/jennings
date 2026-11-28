"""The parts of jennings.coverage.segments that read a trace and need no native core."""

import numpy as np
import pytest

from jennings.coverage import segments as S
from jennings.devices.mpu6502 import MAX_FORKS, MAX_SEGMENTS


def trace(feed=(), stores=(), **kw):
    """A :class:`~jennings.coverage.segments.Trace` of two segments, ten calls."""
    held = {
        "lead": 0,
        "calls": 10,
        "stop": "sp",
        "odd": None,
        "forks": 0,
        "starts": (0x1000, 0x1010),
        "runs": (10, 10),
        "cycles": (20, 30),
        "entry": np.zeros(0x10001, np.uint8),
        "feed": np.array(feed, np.int64).reshape(-1, 3),
        "stores": np.array(stores, np.int64).reshape(-1, 4),
        "accesses": np.array([0x1000 << 17 | 0x2000], np.int64),
        "edges": np.array([0x1000 << 16 | 0x1010], np.int64),
        "again": (np.zeros(0, np.int64), np.zeros(0, np.int64)),
        "arrivals": {},
        "values": {},
        "differs": (),
    }
    return S.Trace(**{**held, **kw})


#: 0x20 own to segment 0, 0x21 held at 5 and 0x22 varied by segment 1, the rest stored by 0.
FEED = [(0, 0x20, 1), (0, 0x21, 5), (0, 0x22, -1), (1, 0x23, 2), (1, 0x30, 0), (1, 0x31, 0)]
STORES = [
    (0, 0x20, 10, 1),
    (1, 0x21, 10, 5),
    (1, 0x22, 10, -1),
    (0, 0x23, 10, -1),
    (0, 0x30, 10, -1),
    (0, 0x31, 10, -1),
]


def test_feed_is_own_held_shared_free_or_driven_by_who_stores_it():
    parts = S.classify(trace(FEED, STORES), free=[(1, 0x30)], driven=[(0x31,)])
    assert parts.own == (frozenset({0x20}), frozenset())
    assert parts.held == ({0x21: 5}, {})
    assert parts.free == (frozenset(), frozenset({0x30, 0x31}))
    assert parts.shared == (frozenset({0x22}), frozenset({0x23}))
    assert parts.deps == (frozenset({1}), frozenset({0}))
    assert parts.groups == (frozenset({0, 1}),) * 2
    assert parts.cells == ((0x20, 0x22, 0x23),) * 2
    assert S._reach(({1}, {2}, set())) == (frozenset({0, 1, 2}), frozenset({1, 2}), frozenset({2}))


def test_a_value_is_held_only_where_every_storer_before_leaves_it():
    t = trace(runs=(10, 10))
    assert S._holds(0, 0x21, 5, {1: (10, 5)}, t)
    assert not S._holds(0, 0x21, 5, {1: (10, 4)}, t)
    assert not S._holds(0, 0x21, 5, {1: (3, 5)}, t), "not every run, and not so at the entry"
    entry = np.zeros(0x10001, np.uint8)
    entry[0x21] = 5
    assert S._holds(0, 0x21, 5, {1: (3, 5)}, trace(entry=entry))


@pytest.mark.parametrize(
    "kw, failed",
    [
        ({"stop": "jam"}, "replay"),
        ({"forks": MAX_FORKS}, "replay"),
        ({"odd": (3, 1, 0x1020, True)}, "segments"),
        ({"odd": (3, MAX_SEGMENTS, None, False)}, "segments"),
        ({"odd": (3, 2, None, False)}, "segments"),
        ({"odd": (3, 1, 0x1020, False)}, "segments"),
        ({"calls": 9}, "replay"),
        ({"cycles": (600, 600)}, "cycles"),
    ],
)
def test_a_trace_is_replayed_only_as_its_calls_were_cut(kw, failed):
    with pytest.raises(S.Refused) as e:
        S._replayed(trace(**kw), 10, 1000)
    assert e.value.failed == failed
    S._replayed(trace(), 10, 1000)


def test_free_locations_and_groups_are_borne_out_by_their_runs():
    parts = S.classify(trace(FEED, STORES))
    S._loose(trace(values={0x30: (0, 1)}), parts, {0x30: (0, 1, 2)})
    cases = [
        (trace(values={0x30: (0, 3)}), {0x30: (0, 1)}, ((), ()), "values"),
        (trace(tuples=({(1, 2), (3, 4)},)), {}, (((0x31, 0x32),), (((1, 2),),)), "values"),
        (trace(differs=((1, 0x30, 0x22),)), {}, ((), ()), "autonomy"),
        (trace(again=(np.array([7], np.int64), np.zeros(0, np.int64))), {}, ((), ()), "accesses"),
        (trace(again=(np.zeros(0, np.int64), np.array([7], np.int64))), {}, ((), ()), "edges"),
    ]
    for t, values, driven, failed in cases:
        with pytest.raises(S.Refused) as e:
            S._loose(t, parts, values, driven)
        assert e.value.failed == failed
    S._loose(trace(differs=((1, 0x30, 0x99),)), parts, {})


def test_volatile_loads_are_assumed_and_volatile_feed_refused():
    loads = np.array([0x1000 << 17 | 0xD012, 0x1003 << 17 | 1 << 16 | 0xD400], np.int64)
    assert S._volatile(trace(accesses=loads), ((0xD000, 0xE000),)) == (0xD012,)
    with pytest.raises(S.Refused) as e:
        S._volatile(trace([(1, 0xD012, 0)]), ((0xD000, 0xE000),))
    assert e.value.failed == "volatile" and "segment 1 (from $1010)" in e.value.detail


def test_cuts_are_chosen_and_joined_while_they_set_more_states_apart():
    def found(cells):
        parts = S.Parts((), (), (), (), (), (), cells)
        return S.Found(trace(), parts, (), (), np.zeros((1, 0)), ())

    scores = {(): found(((),)), (1,): found(((1,),)), (2,): S.Refused("x", "y")}
    scores[(1, 2)] = found(((1,), (2,), ()))

    def look(cuts):
        return scores.get(cuts, found(((),)))

    cuts, best = S._choose(look, [1, 2])
    assert cuts == (1, 2) and best is scores[(1, 2)]
    assert S._score(S.Refused("x", "y")) == (-1, 0)


def test_free_locations_widen_until_they_settle_or_a_run_refuses():
    def parts(shared):
        return S.Parts((), (), (), (shared, frozenset()), (), (), ((), ()))

    def look(cuts, calls, lead, free, values):
        if isinstance(calls, tuple):
            return "found"
        if (0, 0x40) in free:
            return trace(values={0x40: (1, 2)}), parts(frozenset())
        return trace(values={0x40: (1,)}), parts(frozenset({0x40}))

    free, values, got = S._freed(look, (), 10, 0)
    assert (free, values, got) == (frozenset({(0, 0x40)}), {0x40: (1, 2)}, "found")

    def refuses(cuts, calls, lead, free, values):
        raise S.Refused("segments", "no")

    assert S._freed(refuses, (), 10, 0)[2].failed == "segments"

    def grows(cuts, calls, lead, free, values):
        n = len(values.get(0x40, ()))
        return trace(values={0x40: tuple(range(n + 1))}), parts(frozenset({0x40}))

    assert S._freed(grows, (), 10, 0)[2].failed == "values"


def test_an_input_is_no_feed_and_no_volatile_load_assumed():
    loads = np.array([0x1000 << 17 | 0xD41B, 0x1003 << 17 | 0xD418], np.int64)
    fed = trace([(1, 0xD41B, -1), (1, 0x30, 0)], accesses=loads)
    assert S._unfed(fed, ()) is fed
    got = S._unfed(fed, ((0xD41B, 0xD41D),))
    assert got.feed.tolist() == [[1, 0x30, 0]] and got.fed == (0xD41B,)
    assert got.inputs == ((0xD41B, 0xD41D),)
    assert S._volatile(got, ((0xD000, 0xE000),)) == (0xD418,)
