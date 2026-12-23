"""Value slices through transfer, arithmetic, stack and read-modify-write instructions."""

import numpy as np
import pytest

from jennings.provenance import Values

FETCH = [("cycle", "i8"), ("bytes", "u1", 3)]
ACCESS = [
    ("cycle", "i8"),
    ("start", "i8"),
    ("addr", "u2"),
    ("value", "u1"),
    ("write", "?"),
    ("dummy", "?"),
]
STORE = ("S", 0)


def test_stack_and_alu():
    history = np.array(
        [
            (0, [0xA9, 7, 0]),
            (2, [0x48, 0, 0]),
            (5, [0xA9, 0, 0]),
            (7, [0x68, 0, 0]),
            (11, [0x18, 0, 0]),
            (13, [0x69, 2, 0]),
            (15, [0xAA, 0, 0]),
            (17, [0x8E, 0, 4]),
        ],
        dtype=FETCH,
    )
    bus = np.array(
        [(4, 2, 0x1FF, 7, 1, 0), (10, 7, 0x1FF, 7, 0, 0), (20, 17, 0x400, 9, 1, 0)], dtype=ACCESS
    )
    got = Values(history, bus, [True] * 3).origin(2)
    assert got[7, STORE] == {"X": (6, "X")}
    assert got[6, "X"] == {"A": (5, "A")}
    assert got[5, "A"] == {"A": (3, "A"), "C": (4, "C"), "D": None, ("O", 1): None}
    assert got[3, "A"] == {("read", 1): (1, STORE)}
    assert got[1, STORE] == {"A": (0, "A")}
    assert (2, "A") not in got
    external = np.array([(6, 0x1FF)], dtype=[("cycle", "i8"), ("addr", "u2")])
    for trace in (
        Values(history, bus, [True, False, True]),
        Values(history, bus, [True] * 3, external=external),
    ):
        assert trace.origin(2)[3, "A"] == {("read", 1): None}
    bus["value"][1] = 8
    assert Values(history, bus, [True] * 3).origin(2)[3, "A"] == {("read", 1): None}


def test_rmw_and_pointer():
    history = np.array(
        [(0, [0xE6, 0xFB, 0]), (5, [0xB1, 0x10, 0]), (10, [0x85, 0xFC, 0])], dtype=FETCH
    )
    bus = np.array(
        [
            (2, 0, 251, 5, 0, 0),
            (3, 0, 251, 5, 1, 1),
            (4, 0, 251, 6, 1, 0),
            (7, 5, 16, 251, 0, 0),
            (8, 5, 17, 0, 0, 0),
            (9, 5, 251, 6, 0, 0),
            (12, 10, 252, 6, 1, 0),
        ],
        dtype=ACCESS,
    )
    trace = Values(history, bus, [True] * 7)
    assert trace.origin(6)[1, "A"] == {("read", 5): (0, STORE)}
    assert trace.origin(2)[0, STORE] == {("read", 0): None}
    for k in (0, 1):
        with pytest.raises(ValueError):
            trace.origin(k)
    with pytest.raises(ValueError):
        Values(history[::-1], bus, [True] * 7)
    with pytest.raises(ValueError):
        Values(history, bus[::-1], [True] * 7)
    assert not Values(history[:2], bus, [True] * 7).origin(6)
    assert not Values(history, bus[[0, 2, 2]], [True] * 3).origin(2)
