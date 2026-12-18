"""Wires against nybulah's TimedBus: recorded traces of every TimedBus operation in
nybulah's timing tests (tests/fixtures/timedbus, tools/timedbus_trace.py) replay against a
system's sources, rise and schedules, and every level and settle query agrees bit for bit."""

import gzip
import json
from pathlib import Path

import pytest

from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU
from jennings.memory import NativeMemory
from jennings.system import System

TRACES = sorted((Path(__file__).parent / "fixtures" / "timedbus").glob("*.jsonl.gz"))
#: Ticks per second: 16 per microsecond, as the traces are.
HZ = 16_000_000
ATN = 0x04


def idle_system():
    mem = NativeMemory()
    code, _ = Assembler(MPU()).assemble_program("l: JMP l", 0x1000)
    mem[0x1000 : 0x1000 + len(code)] = code
    return System([(MPU(memory=mem, pc=0x1000), HZ)], 1000)


class Replay:  # pylint: disable=too-few-public-methods
    """A trace's TimedBus operations on a system's sources; each query's disagreements."""

    def __init__(self, header):
        self.system = idle_system()
        self.lines = sum(header["lines"])
        self.sources = {}
        for bit in header["lines"]:
            self.system.set_rise(bit.bit_length() - 1, header["rise"])
        self.queries = 0
        self.wrong = []

    def source(self, src):
        if src not in self.sources:
            self.sources[src] = self.system.add_source()
        return self.sources[src]

    def op(self, op):  # pylint: disable=missing-function-docstring
        kind, system = op["op"], self.system
        if kind == "source":
            self.source(op["src"])
        elif kind == "record":
            s = self.source(op["src"])
            for bit in (1 << i for i in range(5)):
                if bit & self.lines:
                    system.drive(s, bit.bit_length() - 1, op["value"] & bit, op["t"])
        elif kind == "schedule":
            changes = [(t, v & self.lines) for t, v in op["changes"]]
            system.schedule(self.source(op["src"]), changes, op["t"], self.lines)
        elif kind == "level":
            self.queries += 1
            got = system.low_at(op["t"]) & self.lines | op["host"] & ATN | op["peers"]
            if got != op["result"]:
                self.wrong.append((op, got))
        elif kind == "settles":
            self.queries += 1
            got = system.next_event(op["t"])
            if got != op["result"]:
                self.wrong.append((op, got))


@pytest.mark.skipif(not TRACES, reason="no TimedBus traces")
@pytest.mark.parametrize("path", TRACES, ids=lambda p: p.name.split(".")[0])
def test_wires_answer_every_timedbus_query_alike(path):
    with gzip.open(path, "rt") as f:
        ops = [json.loads(line) for line in f]
    replay = Replay(ops[0])
    for op in ops[1:]:
        replay.op(op)
    assert not replay.wrong, replay.wrong[:5]


@pytest.mark.skipif(not TRACES, reason="no TimedBus traces")
def test_the_traces_ask_many_queries_of_every_kind():
    kinds = {}
    for path in TRACES:
        with gzip.open(path, "rt") as f:
            for line in f:
                kind = json.loads(line).get("op")
                kinds[kind] = kinds.get(kind, 0) + 1
    assert min(kinds[k] for k in ("level", "settles", "record", "schedule")) > 1000
