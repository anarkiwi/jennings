"""The parts of jennings.coverage.certificate and segments that need no native core."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from jennings.coverage import certificate as V
from jennings.coverage import components as C
from jennings.coverage import driven as D
from jennings.coverage import segments as S

RAM = bytes(0x10000)
DIGEST = hashlib.sha256(RAM).hexdigest()


def joint(**kw):
    held = {
        "state": DIGEST,
        "pc": 0x1000,
        "acc": 0,
        "max_cycles": 1000,
        "exclude": ((0x100, 0x200),),
        "remap": None,
        "feed": (0x2000, 0x2001),
        "preperiod": 2,
        "period": 5,
        "accesses": {(0x1000, C.LOAD): (0x2000, 0x2001), (0x1003, C.STORE): (0xB400,)},
        "edges": ((0x1000, 0x1003),),
    }
    return V.Certificate(**{**held, **kw})


def segmented(**kw):
    held = {
        "state": DIGEST,
        "pc": 0x1000,
        "acc": 0,
        "max_cycles": 1000,
        "remap": None,
        "volatile": ((0xB000, 0xC000),),
        "cuts": (0x1010,),
        "lead": 1,
        "free": ((1, 0x2002),),
        "values": ((0x2002, (0, 1)),),
        "starts": (0x1000, 0x1010),
        "cycles": ((1, 3), (2, 4)),
        "feed": (0x2000,),
        "calls": 14,
        "accesses": {(0x1000, C.LOAD): (0x2000,)},
        "edges": ((0x1000, 0x1010),),
    }
    return V.Segmented(**{**held, **kw})


@pytest.mark.parametrize("cert", [joint(), segmented()])
def test_certificates_go_to_json_values_and_back(cert):
    d = cert.to_dict()
    assert all(isinstance(v, list) for k, v in d.items() if k in ("feed", "edges", "accesses"))
    assert V.from_dict(d) == cert


def test_a_joint_and_a_segmented_certificate_count_their_calls():
    assert joint().calls == 7
    seg = segmented()
    assert (seg.preperiod, seg.period) == (2, 12)


def test_what_does_not_match_the_state_and_remap_is_said(monkeypatch):
    monkeypatch.setattr(V, "state_digest", lambda state: hashlib.sha256(state).hexdigest())
    assert V._mismatch(RAM, joint(), None) is None
    assert V._mismatch(RAM, segmented(), None) is None
    other = bytearray(RAM)
    other[0x2000] = 1
    assert "state" in V._mismatch(bytes(other), joint(), None)
    assert "remap" in V._mismatch(RAM, joint(), "x")
    assert "period" in V._mismatch(RAM, joint(period=0), None)
    assert "cycle per segment" in V._mismatch(RAM, segmented(cycles=((1, 3),)), None)
    assert "cut call" in V._mismatch(RAM, segmented(lead=14), None)
    assert "preperiod" in V._mismatch(RAM, segmented(cycles=((0, 3), (2, 4))), None)


def test_access_and_edge_keys_go_both_ways():
    acc = joint().accesses
    keys = V._access_keys(acc)
    assert keys.tolist() == sorted(keys.tolist())
    assert V._accesses(keys) == acc
    assert V._access_keys({}).size == 0
    edges = ((0x1000, 0x1003), (0x1003, 0x1000))
    assert V._edges(V._edge_keys(edges)) == tuple(sorted(edges))
    assert V._grouped([1, 2, 1 << 4 | 3], 4) == {0: [1, 2], 1: [3]}


def test_spans_remaps_and_repeats():
    assert V._spans([range(4, 8), (0, 2)]) == ((0, 2), (4, 8))
    with pytest.raises(ValueError):
        V._spans([range(0, 8, 2)])
    with pytest.raises(ValueError):
        V._remap_id(None, "x")
    assert V._remap_id(None, None) is None
    assert V.remap_digest({1: [0, 1]}) == V.remap_digest({1: np.array([0, 1])})
    assert V.remap_digest({1: [0, 1]}) != V.remap_digest({1: [1, 0]})
    rows = np.array([[0], [1], [2], [1]], np.uint8)
    assert V._first_repeat(rows, 3) == 1
    assert V._volatile(((0, 0x300),)) == ((0, 0x100), (0x200, 0x300))


def test_spent_calls_grow_their_budget_until_it_is_refused():
    asked = []

    def afford(calls):
        asked.append(calls)
        if calls > 40:
            raise S.Refused("budget", "the repeat is found")
        return 2 * max(calls, 8)

    spent = S.Spent(afford)
    assert (spent.budget, spent.left(5)) == (16, 11), "the runs left under the budget"
    assert spent.left(20) == 27 and asked == [0, 26], "grown past the calls run"
    with pytest.raises(S.Refused) as e:
        spent.left(30)
    assert e.value.failed == "budget"
    free = S.Spent()
    assert (free.left(10**9), free.calls) == (0, 10**9), "no budget: any runs"
    stop = S.Spent(lambda calls: 4 if calls < 4 else None)
    assert stop.left(10) == 0, "a budget given up is any calls"


def test_a_found_shows_no_two_entries_alike_only_where_its_cycles_do():
    rows = np.array([[0, 5], [1, 6], [2, 7], [0, 8], [1, 5], [2, 6]], np.uint8)
    parts = SimpleNamespace(cells=((0x10,), (0x11,)))
    found = SimpleNamespace(feed=(0x10, 0x11), parts=parts, cycles=((0, 3), (0, 4)), rows=rows)
    assert S.never_repeats(found, (0x10, 0x11), 11)
    assert not S.never_repeats(found, (0x10, 0x11), 12), "the joint cycle is 12"
    assert not S.never_repeats(found, (0x10,), 3)
    assert S._by_cycle(found, (0x11,)) == {(0, 4): [1]}
    alike = S._hashed(np.array([[1, 2], [1, 2], [2, 1]], np.uint8))
    assert alike[0] == alike[1] != alike[2]


def test_a_refusal_is_its_own_unclosed_reason():
    e = S.Refused("budget", "more", 3)
    assert (e.failed, e.detail, e.call, str(e)) == ("budget", "more", 3, "more")
    assert S._unclosed(e, 10) is e


def test_driven_groups_are_checked_for_their_form():
    seg = segmented(driven=((0x30, 0x31),), tuples=(((0, 1), (1, 2)),))
    assert V._driven_mismatch(seg) is None
    assert V.from_dict(seg.to_dict()) == seg
    for bad, why in (
        (((0x30, 0x30),), "none in another group"),
        (((),), "has addresses and tuples"),
    ):
        assert why in V._driven_mismatch(segmented(driven=bad, tuples=((),)))
    assert "bytes" in V._driven_mismatch(segmented(driven=((0x30,),), tuples=(((256,),),)))
    assert "a value per" in V._driven_mismatch(segmented(driven=((0x30,),), tuples=(((1, 2),),)))
    assert "not free" in V._driven_mismatch(segmented(driven=((0x2002,),), tuples=(((1,),),)))


def test_tuples_are_held_together_merged_and_split_per_address():
    rows = np.array([[1, 2, 9], [1, 3, 9], [1, 2, 8]], np.uint8)
    got = D._tuples(rows, [0x30, 0x31, 0x32], [(0x30, 0x31), (0x32,)], 1)
    assert got == (((1, 2), (1, 3)), ((9,),))
    assert D._merged(got, (((0, 0),), ((8,), (9,)))) == (((0, 0), (1, 2), (1, 3)), ((8,), (9,)))
    assert D._split(((1, 2), (1, 3), (4, 2))) == (((1,), (4,)), ((2,), (3,)))


def test_the_groups_a_run_made_again_left_state_otherwise_by_are_its_culprits():
    trace = SimpleNamespace(differs={(1, 0x30, 0x40), (1, 0x31, 0x99), (1, 0x50, 0x40)})
    parts = SimpleNamespace(cells=((0x40,), ()))
    groups = ((0x30,), (0x31, 0x32))
    assert D._culprits(trace, parts, groups) == {(0x30,)}


def _part(calls, starts=(0x1000, 0x1010), stop="sp", odd=None, **kw):
    """A decoded part of ``calls`` calls, its items as given."""
    held = {
        "calls": calls,
        "stop": stop,
        "odd": odd,
        "forks": 1,
        "starts": starts,
        "runs": np.array([calls, calls]),
        "cycles": np.array([5, 7]),
        "entry": np.zeros(1, np.uint8),
        "feed": np.array([5 << 9 | 3], np.int64),
        "stores": np.array([6 << 9 | 1], np.int64),
        "stored": np.array([calls], np.int64),
        "accesses": np.array([1], np.int64),
        "edges": np.array([2], np.int64),
        "again": (np.array([], np.int64), np.array([], np.int64)),
        "arrivals": np.array([0x1010 << 32 | 2], np.int64),
        "values": set(),
        "tuples": set(),
        "differs": set(),
    }
    return {**held, **kw}


def test_parts_of_calls_join_as_one_run_of_them():
    a = _part(3, values={(5, 3)}, tuples={(0, b"\x01")})
    b = _part(4, feed=np.array([5 << 9 | 4], np.int64), accesses=np.array([1, 3], np.int64))
    a["arrivals"] = np.array([0x1010 << 32 | 2, 0x1020 << 32 | 1], np.int64)
    got = S._merge([a, b], [0, 3], [3, 4])
    assert (got["calls"], got["forks"], got["runs"].tolist()) == (7, 2, [7, 7])
    assert got["feed"].tolist() == [5 << 9 | 1 << 8], "a value the parts differ on varies"
    assert got["stores"].tolist() == [6 << 9 | 1] and got["stored"].tolist() == [7]
    assert got["accesses"].tolist() == [1, 3] and got["values"] == {(5, 3)}
    assert got["arrivals"].tolist() == [0x1010 << 32 | 2], "what every part's calls arrive at"
    assert S._merge([a], [0], [3]) == a
    short = S._merge([_part(2), b], [0, 3], [3, 4])
    assert short["calls"] == 2, "a part after one cut short is dropped"
    other = S._merge([a, _part(4, starts=(0x1000, 0x1020))], [0, 3], [3, 4])
    assert other["calls"] == 3 and other["odd"] == (3, 1, 0x1020, False)
    assert S._odd_starts(_part(1, starts=(0x1000,)), a) == (1, None)
    keys, counts = S._joined(np.array([7 << 9 | 2, 7 << 9 | 2], np.int64), np.array([1, 2]))
    assert keys.tolist() == [7 << 9 | 2] and counts.tolist() == [3]


def test_a_core_result_is_decoded_with_its_calls_counted_on():
    raw = {
        "calls": 2,
        "stop": "sp",
        "odd": (1, 1, None, True),
        "forks": 3,
        "starts": [0x1000],
        "runs": [2],
        "cycles": [9],
        "entry": b"\x00",
        "feed": np.array([5], np.uint64).tobytes(),
        "stores": b"",
        "stored": b"",
        "accesses": b"",
        "edges": b"",
        "fork_accesses": b"",
        "fork_edges": b"",
        "arrivals": b"",
        "values": [(5, 1)],
        "tuples": [(0, [1, 2])],
        "differs": [],
    }
    got = S._decoded(raw, 10)
    assert got["odd"] == (11, 1, None, True) and got["tuples"] == {(0, b"\x01\x02")}
    assert got["feed"].tolist() == [5] and got["values"] == {(5, 1)}
