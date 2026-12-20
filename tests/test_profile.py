"""Instruction and cycle accounting on a nested JSR sequence."""

import numpy as np
import pytest

from jennings.devices.mpu6502 import Breakpoints, MPU
from jennings.profile import TraceProfile


def test_nested_calls_and_repeated_entries():
    cpu = MPU()
    cpu.pc = 0x1000
    cpu.memory[0x1000:0x1006] = bytes([0x20, 0, 0x20]) * 2
    cpu.memory[0x2000:0x2004] = bytes([0x20, 0, 0x30, 0x60])
    cpu.memory[0x3000:0x3002] = bytes([0xEA, 0x60])
    sp = cpu.sp
    _, trace = cpu.run_until(breaks=Breakpoints(execute=[0x1006]), max_cycles=100, regs=True)
    profile = trace.profile(sp, cpu.processorCycles)
    assert profile.hits()[0x3001] == 2
    assert profile.hits().sum() == 10
    assert profile.subtree({0x2000, 0x3000}) == (40, 2)
    assert profile.subtree({0x3000}) == (16, 2)
    assert profile.subtree({0x1006}) == (0, 0)
    assert profile.cycles_after.tolist() == [6, 12, 14, 20, 26, 32, 38, 40, 46, 52]


def test_boundary_calls():
    start = 2**60
    profile = TraceProfile(
        [1, 2, 1],
        np.array([start, start + 6, start + 8], dtype=np.uint64),
        [5, 5, 3],
        3,
        start + 12,
    )
    assert profile.subtree([1]) == (10, 2)
    assert profile.subtree([2]) == (6, 1)
    assert profile.cycles_after[-1] == start + 12


def test_empty_and_invalid_traces():
    empty = TraceProfile(np.array([], dtype=np.uint16), [], [], 0, 0)
    assert not empty.hits().any()
    assert not empty.cycles_after.size
    assert empty.subtree([]) == (0, 0)
    with pytest.raises(ValueError, match="regs=True"):
        TraceProfile([], [], None, 0, 0)
    with pytest.raises(ValueError, match="equal-length"):
        TraceProfile([1], [], [], 0, 0)
