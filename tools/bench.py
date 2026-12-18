"""Benchmark the 6510 backends on a periodic-routine-shaped program.

A main loop waits for the next line of a beam counter at :data:`COUNTER` and calls a routine
(indexed ``STA $B400,X``, a ``(zp),Y`` copy, illegals); an IRQ fires every ``--irq``
cycles. Prints Mcycles/s per backend as a Markdown table.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time

from tqdm import tqdm

from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU, Breakpoints
from jennings.memory import NativeMemory
from reference import PcodeMPU

ORG, IRQ = 0x1000, 0x2000
#: The I/O block, the beam counter and its control register (bit 8 in bit 7) in it.
IO = (0xB000, 0xC000)
COUNTER, CONTROL = 0xB012, 0xB011
#: The beam: cycles per line and lines.
CPL, LINES = 63, 312
PROGRAM = {
    ORG: """
        main:  LDA $B012
        wait:  CMP $B012
               BEQ wait
               JSR play
               JMP main
        play:  LDX #$18
        out:   LDA $3000,X
               EOR $FB
               STA $B400,X
               DEX
               BPL out
               LDY #$3F
        copy:  LDA ($FC),Y
               STA ($FE),Y
               DEY
               BPL copy
               LAX $F0
               SAX $F1
               DCP $F2
               ISC $F3
               SLO $F4
               RLA $F5
               ALR #$7F
               ANC #$80
               SBX #$01
               INC $FB
               RTS
    """,
    IRQ: """
               PHA
               TXA
               PHA
               INC $B019
               LDA $BC0D
               PLA
               TAX
               PLA
               RTI
    """,
}


def image() -> bytearray:
    """64 KiB with the program, IRQ vector, output table and zp pointers."""
    ram = bytearray(0x10000)
    for org, src in PROGRAM.items():
        code = Assembler(MPU()).assemble_program(src, org)[0]
        ram[org : org + len(code)] = code
    ram[0xFFFE], ram[0xFFFF] = IRQ & 0xFF, IRQ >> 8
    ram[0x3000:0x3019] = bytes(range(0x19))
    ram[0xFC:0x100] = bytes((0x00, 0x40, 0x00, 0x50))
    return ram


def drive_step(mpu, total: int, period: int) -> None:
    due = period
    while mpu.processorCycles < total:
        mpu.step()
        if mpu.processorCycles >= due:
            mpu.irq()
            due += period


def drive_run_until(mpu, total: int, period: int) -> None:
    mpu.irq_due = period
    mpu.run_until(max_cycles=total - 1, stop_on_jam=False, irq_period=period)


def drive_breaks(watch: bool):
    """:func:`drive_run_until` with an execute breakpoint, and with ``watch`` a write
    watchpoint, the program never reaches."""

    def drive(mpu, total: int, period: int) -> None:
        breaks = Breakpoints([0xFFF0])
        if watch:
            breaks.watch(0x9000, write=True)
        mpu.irq_due = period
        mpu.run_until(max_cycles=total - 1, stop_on_jam=False, irq_period=period, breaks=breaks)

    return drive


def reference_list():
    mpu = PcodeMPU(memory=list(image()), pc=ORG)
    return mpu, drive_step


def native(observe: bool = False):
    mem = NativeMemory(image())
    mem.io = IO
    mem.raster_model(COUNTER, CONTROL, 7, CPL, LINES)
    if observe:
        log = []
        mem.observe_data_access(on_write=lambda a, v: log.append(v), writes=range(0xB400, 0xB419))
    return MPU(memory=mem, pc=ORG)


BACKENDS = {
    "(a) P-Code reference, list": reference_list,
    "(c) native step()": lambda: (native(), drive_step),
    "(d) native run_until": lambda: (native(), drive_run_until),
    "(d') native run_until + output-write observer": lambda: (native(True), drive_run_until),
    "(e) native run_until + execute breakpoint": lambda: (native(), drive_breaks(False)),
    "(e') native run_until + execute breakpoint and watchpoint": lambda: (
        native(),
        drive_breaks(True),
    ),
}


def _state(mpu):
    return (mpu.pc, mpu.a, mpu.x, mpu.y, mpu.sp, mpu.p)


def run(name: str, cycles: int, period: int):
    mpu, drive = BACKENDS[name]()
    t0 = time.perf_counter()
    drive(mpu, cycles, period)
    dt = time.perf_counter() - t0
    return mpu.processorCycles, dt, _state(mpu)


def threaded(n: int, cycles: int, period: int) -> float:
    mpus = [native() for _ in range(n)]
    threads = [threading.Thread(target=drive_run_until, args=(m, cycles, period)) for m in mpus]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.perf_counter() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cycles", type=int, default=20_000_000)
    ap.add_argument("--irq", type=int, default=20_000, help="cycles between IRQs")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--thread-cycles", type=int, default=500_000_000)
    ap.add_argument("--only", nargs="*", default=None, help="backend name prefixes, e.g. (c) (d)")
    ap.add_argument(
        "--dump",
        metavar="IMAGE",
        help="write the 64 KiB image (start $%04X) for the Rust bench example and exit" % ORG,
    )
    args = ap.parse_args(argv)
    if args.dump:
        with open(args.dump, "wb") as f:
            f.write(image())
        return 0
    names = [n for n in BACKENDS if not args.only or any(n.startswith(p) for p in args.only)]
    rows, states = [], {}
    for name in tqdm(names, unit="backend"):
        cyc, dt, state = run(name, args.cycles, args.irq)
        states[name] = state
        rows.append((name, cyc / dt / 1e6, dt))
    print("| backend | Mcycles/s | wall s |")
    print("|---|---:|---:|")
    for name, mcs, dt in rows:
        print("| %s | %.2f | %.2f |" % (name, mcs, dt))
    native_states = {s for n, s in states.items() if "native" in n}
    if len(native_states) > 1:
        print("backends disagree on the final state: %r" % states, file=sys.stderr)
        return 1
    if args.threads:
        one = threaded(1, args.thread_cycles, args.irq)
        many = threaded(args.threads, args.thread_cycles, args.irq)
        print(
            "\n%d threads x %d cycles via run_until: wall %.2f s vs %.2f s single (%.2fx)"
            % (args.threads, args.thread_cycles, many, one, many / one)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
