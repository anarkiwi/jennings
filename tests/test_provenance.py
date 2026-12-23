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
    assert trace.origin(6, addressed=True)[1, "A"] == {
        ("read", 3): None,
        ("read", 4): None,
        ("read", 5): (0, STORE),
        "Y": None,
        ("O", 1): None,
    }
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


def test_hosted_table():
    history = np.array(
        [
            (0, [0xA9, 7, 0]),
            (2, [0x8D, 1, 4]),
            (6, [0xA2, 1, 0]),
            (10, [0xBD, 0, 4]),
            (14, [0x9D, 0, 0xD4]),
        ],
        dtype=FETCH,
    )
    bus = np.array(
        [(5, 2, 0x401, 7, 1, 0), (13, 10, 0x401, 7, 0, 0), (18, 14, 0xD401, 7, 1, 0)], dtype=ACCESS
    )
    ram = [True, True, False]
    trace = Values(history, bus, ram, boundaries=[0, 10])
    graph = trace.origin(2, addressed=True)
    assert graph[4, STORE] == {"A": (3, "A"), "X": None, ("O", 1): None, ("O", 2): None}
    assert graph[3, "A"]["read", 1] == (1, STORE)
    assert graph[3, "A"]["X"] is None
    assert graph[1, STORE]["A"] == (0, "A")
    assert Values(history, bus, ram, boundaries=[6]).origin(2, addressed=True)[3, "A"]["X"] == (
        2,
        "X",
    )
    with pytest.raises(ValueError, match="boundaries"):
        Values(history, bus, ram, boundaries=[6, 0])


def test_observed_branch_and_join():
    history = np.array(
        [
            (0, [0xA9, 1, 0], 0x1000),
            (2, [0xD0, 3, 0], 0x1002),
            (5, [0x8D, 0, 4], 0x1007),
            (9, [0x8D, 1, 4], 0x100A),
            (20, [0xA9, 0, 0], 0x1000),
            (22, [0xD0, 3, 0], 0x1002),
            (24, [0x4C, 10, 16], 0x1004),
            (27, [0x8D, 1, 4], 0x100A),
            (40, [0x8D, 0, 4], 0x1007),
        ],
        dtype=FETCH + [("pc", "u2")],
    )
    bus = np.array(
        [
            (8, 5, 0x400, 1, 1, 0),
            (12, 9, 0x401, 1, 1, 0),
            (30, 27, 0x401, 0, 1, 0),
            (43, 40, 0x400, 3, 1, 0),
        ],
        dtype=ACCESS,
    )
    trace = Values(history, bus, [True] * 4, boundaries=[0, 20, 40])
    assert trace.origin(0)[2, STORE] == {"A": (0, "A")}
    graph = trace.origin(0, control=True)
    assert graph[2, STORE]["control"] == (1, "PC")
    assert graph[1, "PC"] == {"Z": (0, "Z")}
    assert trace.origin(3, control=True)[8, STORE] == {"A": None}
    trace = Values(history[:-1], bus[:-1], [True] * 3, boundaries=[0, 20])
    for k in (1, 2):
        assert "control" not in trace.origin(k, control=True)[k * 4 - 1, STORE]


def test_loop_branch_ends_at_exit():
    history = np.array(
        [
            (0, [0xA2, 2, 0], 0x1000),
            (2, [0x8E, 0, 4], 0x1002),
            (6, [0xCA, 0, 0], 0x1005),
            (8, [0xD0, 0xFA, 0], 0x1006),
            (11, [0x8E, 0, 4], 0x1002),
            (15, [0xCA, 0, 0], 0x1005),
            (17, [0xD0, 0xFA, 0], 0x1006),
            (19, [0x8E, 1, 4], 0x1008),
        ],
        dtype=FETCH + [("pc", "u2")],
    )
    bus = np.array(
        [(5, 2, 0x400, 2, 1, 0), (14, 11, 0x400, 1, 1, 0), (22, 19, 0x401, 0, 1, 0)], dtype=ACCESS
    )
    trace = Values(history, bus, [True] * 3)
    graph = trace.origin(1, control=True)
    assert graph[4, STORE]["control"] == (3, "PC")
    assert graph[3, "PC"] == {"Z": (2, "Z")}
    final = trace.origin(2, control=True)
    assert final[7, STORE] == {"X": (5, "X")}
    assert final[5, "X"]["control"] == (3, "PC")
