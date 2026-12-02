"""The parts of jennings.memo.flow that need no native core."""

import types

import numpy as np
import pytest

from jennings import kept, memo
from jennings.devices.mpu6502 import REG
from jennings.memory import NATIVE

#: Tests whose graphs are condensed by the native core.
needs_native = pytest.mark.skipif(not NATIVE, reason="native core not built")


def test_census_accesses_become_orbit_keys_of_data_loads_and_stores_only():
    pc, addr, io = 0x1234, 0x0F00, [range(0xD000, 0xE000)]
    census = [pc << 19 | kind << 16 | addr for kind in range(6)]
    keys = memo._orbit_keys(census, io).tolist()
    assert keys == [pc << 17 | addr, pc << 17 | 1 << 16 | addr]


def test_a_read_of_a_volatile_address_gives_no_keys():
    io = [range(0xD000, 0xE000)]
    load, store, read = (0x1000 << 19 | k << 16 | 0xD012 for k in (0, 2, 4))
    assert memo._orbit_keys([load], io) is None and memo._orbit_keys([read], io) is None
    assert memo._orbit_keys([store, 0x1000 << 19 | 0x0400], io) is not None


def test_the_first_repeat_is_the_first_row_seen_before():
    rows = np.array([[1, 2], [3, 4], [5, 6], [3, 4], [1, 2]], np.uint8)
    assert memo._first_repeat(rows) == (1, 3)
    assert memo._first_repeat(rows[:3]) is None


def test_the_whole_state_is_memory_outside_volatile_and_the_carried_registers():
    cells = memo.state_cells(keep=[range(0x10, 0x20)], volatile=[range(0x18, 0x1C)])
    assert cells[:12] == [*range(0x10, 0x18), *range(0x1C, 0x20)]
    assert cells[12:] == [REG + r for r in memo.STATE_REGS]
    assert memo._spans([range(2, 5)]) == [(2, 5)]


def comps_of(deps, sites):
    """A stand-in for learned Components: ``deps`` and ``sites``, every location fed."""
    feed = set(deps) | {s for v in deps.values() for s in v}
    return types.SimpleNamespace(feed=feed, deps=deps, sites=sites)


@needs_native
def test_sink_groups_are_left_out_and_joined_where_a_site_depends_on_two():
    deps = {1: {1}, 2: {1, 2}, 3: {1, 3, 4}, 4: {3, 4}, 5: {5}, 6: {6}}
    sites = {(0x10, "b"): {2}, (0x20, "r"): {3, 5}, (0x30, "b"): {6}, (0x40, "v"): {2, 6}}
    kept_cells, found, depth = kept.units(comps_of(deps, sites))
    assert kept_cells == [1] and depth == 2
    assert sorted((u.cells, u.context) for u in found) == [
        ([2], [1]),
        ([3, 4, 5], [1]),
        ([6], []),
    ]


@needs_native
def test_sink_groups_are_in_closure_order_whatever_the_order_of_the_dependences():
    deps = {9: {0}, 7: {0, 8}, 8: {0, 7}, 1: {0}, 3: {0}, 0: {0}}
    got = {
        tuple(tuple(u.cells) for u in kept.units(comps_of(dict(order), {}))[1])
        for order in (sorted(deps.items()), sorted(deps.items(), reverse=True), deps.items())
    }
    assert got == {((1,), (3,), (9,), (7, 8))}


def test_a_cycle_maps_every_call_to_the_stepped_call_of_its_phase():
    cycle = kept.Cycle(np.zeros((9, 1), np.uint8), [0], 1, 2, 3, None, (), None)
    assert [cycle.phase(t) for t in range(10)] == [0, 1, 2, 3, 4, 2, 3, 4, 2, 3]


def test_events_merge_into_sorted_unique_arrays_however_they_are_chunked(monkeypatch):
    rng = np.random.default_rng(3)
    parts = [rng.integers(0, 50, (2, n), dtype=np.uint64) for n in rng.integers(0, 20, 40)]
    events = kept.Events()
    monkeypatch.setattr(events, "size", 1 << 22)
    for accesses, edges in parts:
        events.add(accesses, edges)
    got = events.merge()
    for i in range(2):
        assert got[i].tolist() == sorted(set(np.concatenate([p[i] for p in parts]).tolist()))


class Counted(kept.Cycle):
    """A cycle whose calls step a unit counting modulo ``n`` past a kept counter of period 3."""

    def __init__(self, rows, n, fail=lambda t, own: False):
        super().__init__(rows, [0, 1], 1, 0, 3, None, (), None)
        self.n, self.fail, self.met = n, fail, []

    def call(self, t, unit, own):
        v = own[0]
        self.met.append((t, v))
        if self.fail(t, v):
            return None
        after = bytes([(self.rows[self.phase(t)][0] + 1) % 3])
        return bytes([(v + 1) % self.n]), np.array([v], np.uint64), np.array([t % 3]), after


def counted_rows(calls, n):
    """The stepped rows of :class:`Counted`: the kept counter, then the unit's."""
    t = np.arange(calls + 1)
    return np.stack([t % 3, t % n], 1).astype(np.uint8)


def test_a_unit_is_followed_past_the_stepped_calls_until_it_repeats_at_the_cycle_start():
    cycle, unit, events = Counted(counted_rows(6, 10), 10), kept.Unit([1], [0]), kept.Events()
    assert kept.follow(cycle, unit, {0: 0, 1: 1}, events)
    assert [t for t, _v in cycle.met] == list(range(6, 30)) and unit.runs == 24
    assert all(v == t % 10 for t, v in cycle.met)
    assert events.merge()[0].tolist() == list(range(10)) and unit.steps == 36 - 6


def test_a_unit_stops_where_a_situation_cannot_be_run_or_runs_pass_the_bound(monkeypatch):
    rows = counted_rows(6, 10)
    failing = Counted(rows, 10, fail=lambda t, v: v == 8)
    assert not kept.follow(failing, kept.Unit([1], [0]), {0: 0, 1: 1}, kept.Events())
    monkeypatch.setattr(kept, "RUNS", 2)
    bounded = Counted(rows, 10)
    assert not kept.follow(bounded, kept.Unit([1], [0]), {0: 0, 1: 1}, kept.Events())
    assert len(bounded.met) == 2


def test_a_run_leaving_the_kept_cycle_stops_the_unit():
    class Strayed(Counted):
        """A cycle whose runs leave the kept counter at 0."""

        def call(self, t, unit, own):
            return super().call(t, unit, own)[:3] + (bytes([0]),)

    assert not kept.follow(
        Strayed(counted_rows(6, 10), 10), kept.Unit([1], [0]), {0: 0, 1: 1}, kept.Events()
    )
