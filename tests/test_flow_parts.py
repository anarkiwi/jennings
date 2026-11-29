"""The parts of jennings.memo.flow that need no native core."""

import numpy as np

from jennings import memo
from jennings.devices.mpu6502 import REG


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
